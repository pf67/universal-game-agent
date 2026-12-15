import type { AtomicUiElement, AtomicVisibleTextBlock } from '../../contracts/surface'
import type { PerceptionProvider } from '../pipeline'

import { classifyElementZone, computeStableEntityId } from '../scene-key'

const GENERIC_SHARED_REGIONS = new Set([
  'header',
  'nav',
  'main',
  'aside',
  'footer',
  'section',
  'article',
  'body',
  'dialog',
  'banner',
  'navigation',
  'complementary',
  'contentinfo',
  'region',
  'status',
  'alert',
  'h1',
  'h2',
  'h3',
])

const PURE_NUMERIC_OR_CLOCK_RE = /^[\d\s:/.,+%()\-·•|◈⚔⚑×↗↑↓←→]+$/u

function cleanShortBadgeCandidate(raw: string, maxChars: number): string | undefined {
  const trimmed = raw
    .replace(/^[\s,.;:|/()[\]{}"'<>·•\-+—–]+|[\s,.;:|/()[\]{}"'<>·•\-+—–]+$/gu, '')
    .replace(/\s+/g, ' ')
    .trim()
  if (trimmed.length < 2 || trimmed.length > maxChars)
    return undefined
  if (PURE_NUMERIC_OR_CLOCK_RE.test(trimmed))
    return undefined
  if (/^\d+\s*(?:秒|s|ms)$/iu.test(trimmed))
    return undefined
  return trimmed
}

/**
 * Language-agnostic short-insertion extractor: finds newly inserted short status
 * phrases (`2..maxChars` chars) in `currText` compared with `prevText` using
 * common prefix/suffix stripping and greedy unchanged-chunk anchoring (`>= 4` chars).
 * Works across unspaced CJK strings and spaced Latin text without any vocabulary list.
 */
export function extractInsertedShortBadges(
  prevText: string,
  currText: string,
  maxChars = 24,
): string[] {
  const prev = prevText.replace(/\s+/g, ' ').trim()
  const curr = currText.replace(/\s+/g, ' ').trim()
  if (!prev || !curr || prev === curr)
    return []

  let prefixLen = 0
  const minLen = Math.min(prev.length, curr.length)
  while (prefixLen < minLen && prev[prefixLen] === curr[prefixLen])
    prefixLen += 1

  let suffixLen = 0
  while (
    suffixLen < (minLen - prefixLen)
    && prev[prev.length - 1 - suffixLen] === curr[curr.length - 1 - suffixLen]
  ) {
    suffixLen += 1
  }

  const prevMid = prev.slice(prefixLen, prev.length - suffixLen)
  const currMid = curr.slice(prefixLen, curr.length - suffixLen)
  if (!currMid)
    return []

  // Single clean insertion (`prevMid` is empty, e.g. badge node inserted inside card container)
  if (prevMid.length === 0) {
    const single = cleanShortBadgeCandidate(currMid, maxChars)
    return single ? [single] : []
  }

  // Multi-spot change: anchor unchanged substrings of length >= 5 from `prevMid` in monotonic order
  const badges: string[] = []
  let currCursor = 0
  let prevCursor = 0
  const anchorMin = 5

  while (prevCursor + anchorMin <= prevMid.length && currCursor < currMid.length) {
    const probe = prevMid.slice(prevCursor, prevCursor + anchorMin)
    const foundAt = currMid.indexOf(probe, currCursor)
    if (foundAt < 0) {
      prevCursor += 1
      continue
    }
    if (foundAt > currCursor) {
      const inserted = cleanShortBadgeCandidate(currMid.slice(currCursor, foundAt), maxChars)
      if (inserted && !badges.includes(inserted))
        badges.push(inserted)
    }
    let matchLen = anchorMin
    while (
      prevCursor + matchLen < prevMid.length
      && currCursor + (foundAt - currCursor) + matchLen < currMid.length
      && prevMid[prevCursor + matchLen] === currMid[foundAt + matchLen]
    ) {
      matchLen += 1
    }
    prevCursor += matchLen
    currCursor = foundAt + matchLen
  }

  if (currCursor < currMid.length) {
    const tail = cleanShortBadgeCandidate(currMid.slice(currCursor), maxChars)
    if (tail && !badges.includes(tail))
      badges.push(tail)
  }

  return badges.slice(0, 3)
}

function extractSpecificRegionTokens(region: string): string[] {
  const trimmed = region.trim()
  if (!trimmed || GENERIC_SHARED_REGIONS.has(trimmed.toLowerCase()))
    return []
  return trimmed
    .split(/[\s·•|:/()[\]\-,，]+/u)
    .map(part => part.trim())
    .filter(part => part.length >= 2 && !/^\d+$/u.test(part) && !GENERIC_SHARED_REGIONS.has(part.toLowerCase()))
}

/**
 * Guardrail 2 fallback for observations without pre-extracted DOM `containerTokens`:
 * Maps each `visibleTextBlock` to matching elements ONLY when the block exclusively
 * corresponds to `1..maxContainerInteractiveDescendants` controls (never shared regions).
 */
function buildExclusiveBlockMap(
  elements: readonly AtomicUiElement[],
  blocks: readonly AtomicVisibleTextBlock[],
  maxInteractive: number,
): Map<string, string> {
  const blockTextByRef = new Map<string, string>()

  for (const block of blocks) {
    const reg = block.region.trim()
    if (!reg || GENERIC_SHARED_REGIONS.has(reg.toLowerCase()) || block.text.length > 220)
      continue
    const tokens = extractSpecificRegionTokens(reg)
    if (tokens.length === 0)
      continue

    const matched = elements.filter((el) => {
      if (el.inNavigation)
        return false
      if (el.regionHint && el.regionHint.trim() === reg)
        return true
      const hay = `${el.name} ${el.regionHint ?? ''}`
      // Require the most specific trailing token (e.g. card/region proper name) to match
      const primaryToken = tokens.at(-1)!
      return primaryToken.length >= 2 && hay.includes(primaryToken)
    })

    if (matched.length >= 1 && matched.length <= maxInteractive) {
      for (const el of matched) {
        const existing = blockTextByRef.get(el.ref)
        if (!existing || block.text.length < existing.length)
          blockTextByRef.set(el.ref, block.text)
      }
    }
  }

  return blockTextByRef
}

function hasActiveEmphasisInStyleSig(styleSig: string | undefined): boolean {
  if (!styleSig)
    return false
  return styleSig.includes('aria_hl=1')
    || styleSig.includes('outline=active')
    || styleSig.includes('shadow=ring')
}

function assignStableEntityIds(elements: readonly AtomicUiElement[], viewport: { width: number, height: number }): AtomicUiElement[] {
  const seenCounts = new Map<string, number>()
  return elements.map((el) => {
    const baseKey = `${el.role}|${el.tag}|${el.name.trim().toLowerCase()}|${el.inDialog ? 'd' : 'b'}`
    const ord = seenCounts.get(baseKey) ?? 0
    seenCounts.set(baseKey, ord + 1)
    return {
      ...el,
      entityId: el.entityId ?? computeStableEntityId(el, ord),
      zone: el.zone ?? classifyElementZone(el, viewport),
    }
  })
}

/**
 * Universal DOM Affordance Provider (`M3-1`, Guardrail 2):
 * - Assigns cross-step stable `entityId` and structural `zone`;
 * - Diffs each element's Lowest Exclusive Container `C(el)` (`<= K` interactive controls)
 *   between `previousObservation` and `observation` to surface newly appeared short status
 *   badges (`containerBadgeDelta`, `<= 24` chars) without cross-container broadcast;
 * - Detects relative visual emphasis (`highlighted`) via frame-to-frame style deltas,
 *   sibling style outliers, ARIA selection states, or exclusive badge activation —
 *   with zero hardcoded CSS border styles (`dashed`) or game vocabulary.
 */
export const domAffordanceProvider: PerceptionProvider = {
  providerId: 'dom-affordance',
  produces: ['elements', 'text'],
  when: ctx => ctx.observation.elements.length > 0 && ctx.observation.surfaceMode !== 'pixel',
  run: async (ctx) => {
    const maxInteractive = ctx.tuning.perception.maxContainerInteractiveDescendants
    const maxBadgeChars = ctx.tuning.perception.maxBadgeTokenChars
    const currWithIds = assignStableEntityIds(ctx.observation.elements, ctx.observation.viewport)
    const prevWithIds = ctx.previousObservation
      ? assignStableEntityIds(ctx.previousObservation.elements, ctx.previousObservation.viewport)
      : []

    const prevByEntityId = new Map<string, AtomicUiElement>()
    for (const prevEl of prevWithIds) {
      if (prevEl.entityId)
        prevByEntityId.set(prevEl.entityId, prevEl)
    }

    const currBlockByRef = buildExclusiveBlockMap(currWithIds, ctx.observation.visibleTextBlocks, maxInteractive)
    const prevBlockByEntityId = new Map<string, string>()
    if (ctx.previousObservation) {
      const prevBlockByRef = buildExclusiveBlockMap(prevWithIds, ctx.previousObservation.visibleTextBlocks, maxInteractive)
      for (const prevEl of prevWithIds) {
        const txt = prevBlockByRef.get(prevEl.ref)
        if (prevEl.entityId && txt)
          prevBlockByEntityId.set(prevEl.entityId, txt)
      }
    }

    // Sibling style-outlier analysis per (zone, role): if only a subset of >= 3 siblings carry a distinct style signature
    const styleCountsByGroup = new Map<string, Map<string, number>>()
    const groupTotals = new Map<string, number>()
    for (const el of currWithIds) {
      if (el.disabled || el.inNavigation || !el.visualStyleSig)
        continue
      const gKey = `${el.zone ?? 'main'}|${el.role}`
      groupTotals.set(gKey, (groupTotals.get(gKey) ?? 0) + 1)
      const map = styleCountsByGroup.get(gKey) ?? new Map<string, number>()
      map.set(el.visualStyleSig, (map.get(el.visualStyleSig) ?? 0) + 1)
      styleCountsByGroup.set(gKey, map)
    }

    const affordanceChangedLines: string[] = []
    const entityAddedIds: string[] = []
    const entityChangedIds: string[] = []

    const enrichedElements = currWithIds.map((el) => {
      const prevEl = el.entityId ? prevByEntityId.get(el.entityId) : undefined
      if (!prevEl && el.entityId)
        entityAddedIds.push(el.entityId)

      let newlyInsertedBadges: string[] = []
      const currContainerHaystack = el.containerTokens
        ? el.containerTokens.join(' ')
        : (currBlockByRef.get(el.ref) ?? '')
      if (prevEl?.containerTokens && el.containerTokens) {
        const prevTokens = new Set(prevEl.containerTokens.map(t => t.trim().toLowerCase()))
        newlyInsertedBadges = el.containerTokens
          .filter(tok => !prevTokens.has(tok.trim().toLowerCase()))
          .map(tok => cleanShortBadgeCandidate(tok, maxBadgeChars))
          .filter((tok): tok is string => Boolean(tok))
          .slice(0, 3)
      }
      else if (prevEl && el.entityId) {
        const prevBlk = prevBlockByEntityId.get(el.entityId)
        const currBlk = currBlockByRef.get(el.ref)
        if (prevBlk && currBlk && prevBlk !== currBlk)
          newlyInsertedBadges = extractInsertedShortBadges(prevBlk, currBlk, maxBadgeChars)
      }

      // Persist dynamically discovered container badges across multi-step interactions
      // as long as the badge text remains physically present inside C(el), and prune the moment it disappears
      let badgeDelta = newlyInsertedBadges
      if (el.entityId) {
        const priorActive = ctx.cache.activeBadgesByEntityId.get(el.entityId) ?? []
        const retained = currContainerHaystack
          ? priorActive.filter(b => currContainerHaystack.includes(b))
          : []
        const mergedActive = [...new Set([...newlyInsertedBadges, ...retained])].slice(0, 3)
        if (mergedActive.length > 0)
          ctx.cache.activeBadgesByEntityId.set(el.entityId, mergedActive)
        else
          ctx.cache.activeBadgesByEntityId.delete(el.entityId)
        badgeDelta = mergedActive
      }

      let highlighted = Boolean(el.highlighted)
      let highlightReason = el.highlightReason

      if (!el.disabled && !el.inNavigation) {
        if (hasActiveEmphasisInStyleSig(el.visualStyleSig)) {
          const prevHadEmphasis = hasActiveEmphasisInStyleSig(prevEl?.visualStyleSig)
          if (!prevEl || !prevHadEmphasis || el.visualStyleSig?.includes('aria_hl=1')) {
            highlighted = true
            highlightReason = highlightReason ?? (prevEl ? 'style_delta_prev' : 'active_emphasis')
          }
        }
        if (!highlighted && prevEl?.visualStyleSig && el.visualStyleSig && prevEl.visualStyleSig !== el.visualStyleSig) {
          highlighted = true
          highlightReason = 'style_delta_prev'
        }
        if (!highlighted && el.visualStyleSig) {
          const gKey = `${el.zone ?? 'main'}|${el.role}`
          const total = groupTotals.get(gKey) ?? 0
          const count = styleCountsByGroup.get(gKey)?.get(el.visualStyleSig) ?? 0
          if (total >= 3 && count >= 1 && count <= Math.floor(total / 2) && hasActiveEmphasisInStyleSig(el.visualStyleSig)) {
            highlighted = true
            highlightReason = 'style_outlier_sibling'
          }
        }
        if (!highlighted && badgeDelta.length > 0) {
          highlighted = true
          highlightReason = 'exclusive_container_badge_delta'
        }
      }

      const hadPrevHighlight = Boolean(prevEl?.highlighted)
      const affordanceMutated = Boolean(
        prevEl && (
          newlyInsertedBadges.length > 0
          || (highlighted && !hadPrevHighlight)
        ),
      )

      if (affordanceMutated) {
        if (el.entityId)
          entityChangedIds.push(el.entityId)
        const parts: string[] = []
        if (highlighted)
          parts.push('highlighted')
        if (newlyInsertedBadges.length > 0)
          parts.push(`+badge="${newlyInsertedBadges.join(', ')}"`)
        affordanceChangedLines.push(`${el.ref}[${el.role}] ${el.name || el.tag} (${parts.join(', ')})`)
      }

      return {
        ...el,
        ...(highlighted ? { highlighted: true, highlightReason } : {}),
        ...(badgeDelta.length > 0 ? { containerBadgeDelta: badgeDelta } : {}),
      }
    })

    const currIdSet = new Set(enrichedElements.map(e => e.entityId).filter((id): id is string => Boolean(id)))
    const entityRemovedIds = prevWithIds
      .map(e => e.entityId)
      .filter((id): id is string => typeof id === 'string' && id.length > 0)
      .filter(id => !currIdSet.has(id))

    const prevDiff = ctx.observation.diffFromPrevious
    const mergedChangedElements = prevDiff
      ? [...new Set([...affordanceChangedLines, ...prevDiff.changedElements])].slice(0, 16)
      : affordanceChangedLines.slice(0, 16)
    const nextDiff = prevDiff
      ? {
          ...prevDiff,
          changed: prevDiff.changed || affordanceChangedLines.length > 0,
          changedElements: mergedChangedElements,
        }
      : undefined

    const narrativeDelta = (nextDiff?.addedTextSnippets ?? [])
      .map(s => s.replace(/\s+/g, ' ').trim())
      .filter(Boolean)
      .slice(0, 4)
      .join(' | ')

    return {
      patch: {
        elements: enrichedElements,
        ...(nextDiff ? { diffFromPrevious: nextDiff } : {}),
        layerV2: {
          ...ctx.observation.layerV2,
          textSource: 'dom',
          ...(narrativeDelta ? { narrativeDelta } : {}),
          entityAddedIds,
          entityChangedIds,
          entityRemovedIds,
        },
      },
    }
  },
}
