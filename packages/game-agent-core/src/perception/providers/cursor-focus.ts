import type { ObservationFocusInfo } from '../../contracts/observation-v2'
import type { PerceptionProvider } from '../pipeline'

import { driverSupportsPointerInput } from '../../contracts/observation-v2'

const LEADING_CURSOR_RE = /^[▶►▸>→»•●]\s*(\S.*)$/u

/**
 * Gamepad Menu Cursor-Focus Provider (`M3-1`, Guardrail 3):
 * - Runs on non-pointer / gamepad surfaces when OCR text blocks are available;
 * - Extracts the currently highlighted menu item (via leading cursor glyph `▶ / ► / > / →`
 *   among short sibling menu labels) into `observation.layerV2.focus` without generating
 *   any clickable `UiEntity` elements.
 */
export const cursorFocusProvider: PerceptionProvider = {
  providerId: 'cursor-focus',
  produces: ['focus'],
  when: (ctx) => {
    if (driverSupportsPointerInput(ctx.capabilities, ctx.observation.surfaceMode))
      return false
    return Boolean(ctx.observation.layerV2?.ocrBlocks && ctx.observation.layerV2.ocrBlocks.length > 0)
  },
  run: async (ctx) => {
    const blocks = ctx.observation.layerV2?.ocrBlocks ?? []
    const menuCandidates: Array<{ cleanLabel: string, hasCursor: boolean }> = []

    for (const block of blocks) {
      const raw = block.text.trim()
      if (!raw || raw.length > 22)
        continue
      const match = LEADING_CURSOR_RE.exec(raw)
      if (match && match[1]?.trim()) {
        menuCandidates.push({
          cleanLabel: match[1].trim(),
          hasCursor: true,
        })
      }
      else if (raw.length <= 16) {
        menuCandidates.push({
          cleanLabel: raw,
          hasCursor: false,
        })
      }
    }

    const focusedIdx = menuCandidates.findIndex(item => item.hasCursor)
    if (focusedIdx < 0)
      return {}

    const focused = menuCandidates[focusedIdx]!
    const options = menuCandidates.map(item => item.cleanLabel).slice(0, 8)
    const index = focusedIdx + 1
    const total = options.length
    const focus: ObservationFocusInfo = {
      label: focused.cleanLabel,
      index,
      total,
      options,
      description: `▶ "${focused.cleanLabel}" (${index}/${total} in [${options.join(', ')}])`,
    }

    return {
      patch: {
        layerV2: {
          ...ctx.observation.layerV2,
          focus,
        },
      },
    }
  },
}
