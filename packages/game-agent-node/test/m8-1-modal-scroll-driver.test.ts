import type { GameValidationProfile } from '@proj-airi/game-agent-core'

import type { WebPage } from '../src'

import { Buffer } from 'node:buffer'

import { describe, expect, it, vi } from 'vitest'

import { createPlaywrightAtomicSurfaceDriver } from '../src'

describe('m8.1-1 playwright modal inner scroll routing (offline mock WebPage, zero browser launch)', () => {
  it('routes scroll inside an active modal through DOM scrollable container lookup instead of (0,0) mouse.wheel, and centers wheel fallback over active dialog when needed', async () => {
    let simulateDomScrollHandled = true
    const moveCalls: Array<[number, number]> = []
    const wheelCalls: Array<[number, number]> = []

    const fakeLocator: ReturnType<WebPage['locator']> = {
      first: () => fakeLocator,
      count: async () => 1,
      isVisible: async () => true,
      isEnabled: async () => true,
      click: async () => undefined,
      dblclick: async () => undefined,
      hover: async () => undefined,
      fill: async () => undefined,
      selectOption: async () => [],
      textContent: async () => 'Candidate Item 1',
      getAttribute: async () => null,
      evaluate: async () => null as never,
    }

    let snapSeq = 0
    const mockPage: WebPage = {
      url: () => 'http://localhost/modal-scroll-test',
      title: async () => 'Modal Scroll Test',
      viewportSize: () => ({ width: 1600, height: 1000 }),
      screenshot: async () => Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', 'base64'),
      waitForTimeout: async () => undefined,
      locator: () => fakeLocator,
      keyboard: {
        press: async () => undefined,
        type: async () => undefined,
      },
      mouse: {
        click: async () => undefined,
        dblclick: async () => undefined,
        move: async (x, y) => { moveCalls.push([x, y]) },
        down: async () => undefined,
        up: async () => undefined,
        wheel: async (dx, dy) => { wheelCalls.push([dx, dy]) },
      },
      evaluate: vi.fn(async (_fn: unknown, arg?: unknown) => {
        // Distinguish `snap()` observation evaluate (no `{ dx, dy }` arg) vs `scroll` evaluate (`{ ref, dx, dy }`)
        if (arg && typeof arg === 'object' && 'dy' in (arg as Record<string, unknown>)) {
          if (simulateDomScrollHandled) {
            return {
              status: 'scrolled' as const,
              handledInDom: true,
              moved: true,
              wheelFallbackPoint: { x: 800, y: 520 },
            }
          }
          return {
            status: 'wheel_fallback' as const,
            handledInDom: false,
            moved: false,
            wheelFallbackPoint: { x: 800, y: 520 },
          }
        }
        snapSeq += 1
        return {
          url: 'http://localhost/modal-scroll-test',
          title: 'Modal Scroll Test',
          hasCanvas: false,
          hasActiveDialog: true,
          visibleTextBlocks: [{ region: 'dialog', text: `Modal view #${snapSeq}` }],
          elements: [
            {
              ref: 'e36',
              role: 'button',
              tag: 'button',
              name: 'Candidate Item 1',
              disabled: false,
              inDialog: true,
              bbox: { x: 500, y: 360, width: 320, height: 48 },
            },
          ],
        }
      }) as WebPage['evaluate'],
    }

    const profile: GameValidationProfile = {
      profileId: 'modal-scroll-sim',
      gameId: 'modal_scroll_sim',
      displayName: 'Modal Scroll Sim',
      entryUrl: 'http://localhost/modal-scroll-test',
      goal: 'Scroll modal and confirm.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const driver = await createPlaywrightAtomicSurfaceDriver({
      page: mockPage,
      profile,
    })

    // 1. When inner modal scroll container handles `scrollBy` in DOM, `mouse.wheel` is NOT needed
    const res1 = await driver.executeAction({
      action: { op: 'scroll', ref: 'e36', deltaX: 0, deltaY: 320 },
      settleMs: 0,
    })
    expect(res1.dispatched).toBe(true)
    expect(wheelCalls).toHaveLength(0)

    // 2. When DOM container requires `mouse.wheel` fallback over an active modal, moves cursor to modal center `(800, 520)` first!
    simulateDomScrollHandled = false
    const res2 = await driver.executeAction({
      action: { op: 'scroll', deltaX: 0, deltaY: 360 },
      settleMs: 0,
    })
    expect(res2.dispatched).toBe(true)
    expect(moveCalls).toEqual([[800, 520]])
    expect(wheelCalls).toEqual([[0, 360]])
  })
})
