import type { AtomicSurfaceObservation } from '@proj-airi/game-agent-core'

import type { WebPage } from '../src'

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import {
  buildRegisteredAffordancesFromObservation,
  createTrustedObservedEvidenceFromSurface,
  mapRunPolicyToEpistemicSandboxPolicy,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  createCampaignEpistemicSessionWiring,
  EPISTEMIC_ALLOW_TUN_FAKE_IP_FLAG,
  parseRunPolicyCliFlags,
  parseStrictValidationCliArgs,
  resolveEpistemicAllowTunFakeIpOption,
  waitForWebPageHydrationSettle,
} from '../src'

describe('m14-1B & M14-1D node runtime: --epistemic-allow-tun-fake-ip CLI flag and web hydration settle', () => {
  it('parses --epistemic-allow-tun-fake-ip strictly and resolves CLI > env > false precedence across all 3 CLI scripts', () => {
    const spec = {
      valueFlags: new Set(['--epistemic-mode']),
      booleanFlags: new Set(['--campaign', EPISTEMIC_ALLOW_TUN_FAKE_IP_FLAG]),
    }

    const parsedEnabled = parseStrictValidationCliArgs(
      ['--campaign', '--epistemic-mode', 'on_impasse', '--epistemic-allow-tun-fake-ip'],
      spec,
    )
    expect(parsedEnabled.flags.has(EPISTEMIC_ALLOW_TUN_FAKE_IP_FLAG)).toBe(true)
    expect(parsedEnabled.booleanValues.get(EPISTEMIC_ALLOW_TUN_FAKE_IP_FLAG)).toBe(true)

    const parsedExplicitFalse = parseStrictValidationCliArgs(
      ['--campaign', '--epistemic-allow-tun-fake-ip=false'],
      spec,
    )
    expect(parsedExplicitFalse.flags.has(EPISTEMIC_ALLOW_TUN_FAKE_IP_FLAG)).toBe(false)
    expect(parsedExplicitFalse.booleanValues.get(EPISTEMIC_ALLOW_TUN_FAKE_IP_FLAG)).toBe(false)

    const parsedOmitted = parseStrictValidationCliArgs(['--campaign'], spec)
    expect(parsedOmitted.booleanValues.get(EPISTEMIC_ALLOW_TUN_FAKE_IP_FLAG)).toBeUndefined()

    expect(() => parseStrictValidationCliArgs(['--epistemic-allow-tun-fake-ip=invalid'], spec)).toThrow()

    expect(resolveEpistemicAllowTunFakeIpOption(undefined, {})).toBe(false)
    expect(resolveEpistemicAllowTunFakeIpOption(undefined, { AIRI_EPISTEMIC_ALLOW_TUN_FAKE_IP: '1' })).toBe(true)
    expect(resolveEpistemicAllowTunFakeIpOption(true, {})).toBe(true)
    expect(resolveEpistemicAllowTunFakeIpOption(false, { AIRI_EPISTEMIC_ALLOW_TUN_FAKE_IP: '1' })).toBe(false)

    for (const rel of [
      'scripts/generic-web-game-validation.ts',
      'scripts/generic-pixel-game-validation.ts',
      'scripts/generic-desktop-game-validation.ts',
    ]) {
      const src = readFileSync(resolve(__dirname, '../../..', rel), 'utf8')
      expect(src).toContain('--epistemic-allow-tun-fake-ip')
      expect(src).toContain('allowTunFakeIp')
    }
  })

  it('forwards allowTunFakeIp through createCampaignEpistemicSessionWiring to gate TUN Fake-IP 198.18.0.42 end-to-end', async () => {
    const runPolicy = parseRunPolicyCliFlags({
      campaign: true,
      epistemicMode: 'on_impasse',
    })
    const fakeIpDns = async () => [{ address: '198.18.0.42', family: 4 as const }]
    const runWithFlag = async (allowTunFakeIp: boolean) => {
      let transportCalled = 0
      const wiring = createCampaignEpistemicSessionWiring({
        runPolicy,
        allowTunFakeIp,
        dnsLookupImpl: fakeIpDns,
        pinnedTransportImpl: async () => {
          transportCalled += 1
          return {
            status: 200,
            headers: new Headers({ 'content-type': 'text/html' }),
            body: new ReadableStream({
              start(controller) {
                controller.enqueue(new TextEncoder().encode('<html><body><p>Generic rule hint.</p></body></html>'))
                controller.close()
              },
            }),
          }
        },
      })
      const sup = wiring.epistemicSupervisor!
      const obs: AtomicSurfaceObservation = {
        observationId: 'obs-tun-1',
        surfaceHash: 'hash-tun-1',
        capturedAt: '2026-12-14T00:00:00.000Z',
        url: 'https://mock.local/gate',
        title: 'Sealed Gate',
        viewport: { width: 800, height: 600 },
        hasCanvas: false,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'main', text: 'Sealed gate puzzle' }],
        elements: [
          { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Push Gate', disabled: false, bbox: { x: 10, y: 10, width: 120, height: 40 } },
        ],
        evidenceRefs: ['obs-tun-1'],
      }
      const tlId = sup.sandbox.getTimelineId()
      sup.sandbox.recordTrustedLocalProbeAttempt({
        attemptId: 'tun-p1',
        probeSignature: 'click:gate',
        targetObstacleId: 'goal-tun-1',
        timelineId: tlId,
        timelineEpoch: 0,
        stepIndex: 1,
        outcome: 'contradicted',
      })
      sup.sandbox.recordTrustedLocalProbeAttempt({
        attemptId: 'tun-p2',
        probeSignature: 'click:lever',
        targetObstacleId: 'goal-tun-1',
        timelineId: tlId,
        timelineEpoch: 0,
        stepIndex: 2,
        outcome: 'contradicted',
      })
      sup.sandbox.advanceTrustedStep(3)
      sup.sandbox.recordTrustedObservation({
        observationId: 'obs-tun-1',
        stepIndex: 3,
        timelineId: tlId,
        timelineEpoch: 0,
        observation: obs,
        evidenceRefs: ['obs-tun-1'],
      })
      const trustedRec = createTrustedObservedEvidenceFromSurface(obs, {
        evidenceId: 'obs-tun-1',
        timelineId: tlId,
        timelineEpoch: 0,
        stepIndex: 3,
        obstacleContextTag: 'goal-tun-1',
      })
      const auth = sup.authorizeAndIssuePermit({
        escalation: {
          stepIndex: 3,
          timelineId: tlId,
          timelineEpoch: 0,
          policy: mapRunPolicyToEpistemicSandboxPolicy({
            runPolicy,
            hasSearchAdapter: true,
            hasMentorAdapter: false,
          }),
          blockedGoalId: 'goal-tun-1',
          isGoalBlocked: true,
          category: 'unknown_mechanic',
          unresolvedQuestion: 'How does the sealed gate open?',
          evidenceRefs: ['obs-tun-1'],
          observedEvidenceById: { 'obs-tun-1': trustedRec },
          distinctLocalProbes: 2,
          contradictedPredictions: 2,
          localAffordableActionsExhausted: true,
          registeredAffordances: buildRegisteredAffordancesFromObservation({
            observation: obs,
            blockedGoalId: 'goal-tun-1',
            evidenceRef: 'obs-tun-1',
          }),
          consecutiveNoEffectSteps: 3,
        },
        requestId: `req-tun-${String(allowTunFakeIp)}`,
        candidateTerms: [{ text: 'Sealed gate puzzle', origin: 'observed_dialogue', evidenceRefs: ['obs-tun-1'], confidence: 0.9 }],
        currentObservationRefs: ['obs-tun-1'],
      })
      expect(auth.escalationDecision.authorized).toBe(true)
      const searchOut = await wiring.epistemicSearchAdapter!.search({
        permit: auth.queryResult!.permit!,
        request: auth.queryResult!.request!,
        currentStep: 3,
        responseTimelineId: tlId,
        responseTimelineEpoch: 0,
      })
      return { transportCalled, status: searchOut.receipt.status, skippedReason: searchOut.receipt.skippedReason }
    }

    const blocked = await runWithFlag(false)
    expect(blocked.transportCalled).toBe(0)

    const allowed = await runWithFlag(true)
    expect(allowed.transportCalled).toBeGreaterThanOrEqual(1)
  })

  it('waits 0ms extra when page controls are already hydrated, polls briefly while all buttons are disabled, and caps wait cleanly', async () => {
    // 1. Already hydrated -> 0ms extra wait
    const fastWaits: number[] = []
    const fastPage: Pick<WebPage, 'evaluate' | 'waitForTimeout'> = {
      waitForTimeout: async (ms: number) => { fastWaits.push(ms) },
      evaluate: async () => ({
        hasCanvas: false,
        hasLoadingIndicator: false,
        enabledInteractiveCount: 3,
        disabledButtonCount: 0,
      }) as never,
    }
    const fastRes = await waitForWebPageHydrationSettle(fastPage, {
      initialSettleMs: 600,
      maxExtraWaitMs: 2400,
      pollIntervalMs: 300,
    })
    expect(fastRes).toMatchObject({ hydrated: true, polls: 1, extraWaitMs: 0, enabledInteractiveCount: 3 })
    expect(fastWaits).toEqual([600])

    // 2. Primary buttons disabled for 2 polls, enabled on 3rd poll -> settles cleanly after 600ms extra
    const hydratingWaits: number[] = []
    let evalCount = 0
    const hydratingPage: Pick<WebPage, 'evaluate' | 'waitForTimeout'> = {
      waitForTimeout: async (ms: number) => { hydratingWaits.push(ms) },
      evaluate: async () => {
        evalCount += 1
        return {
          hasCanvas: false,
          hasLoadingIndicator: evalCount < 3,
          enabledInteractiveCount: evalCount >= 3 ? 2 : 0,
          disabledButtonCount: evalCount >= 3 ? 0 : 4,
        } as never
      },
    }
    const hydratingRes = await waitForWebPageHydrationSettle(hydratingPage, {
      initialSettleMs: 600,
      maxExtraWaitMs: 2400,
      pollIntervalMs: 300,
    })
    expect(hydratingRes).toMatchObject({ hydrated: true, polls: 3, extraWaitMs: 600, enabledInteractiveCount: 2 })
    expect(hydratingWaits).toEqual([600, 300, 300])

    // 3. Permanently disabled -> caps strictly at maxExtraWaitMs
    const stuckWaits: number[] = []
    const stuckPage: Pick<WebPage, 'evaluate' | 'waitForTimeout'> = {
      waitForTimeout: async (ms: number) => { stuckWaits.push(ms) },
      evaluate: async () => ({
        hasCanvas: false,
        hasLoadingIndicator: true,
        enabledInteractiveCount: 0,
        disabledButtonCount: 2,
      }) as never,
    }
    const stuckRes = await waitForWebPageHydrationSettle(stuckPage, {
      initialSettleMs: 600,
      maxExtraWaitMs: 900,
      pollIntervalMs: 300,
    })
    expect(stuckRes).toMatchObject({ hydrated: false, extraWaitMs: 900 })
    expect(stuckWaits).toEqual([600, 300, 300, 300])
  })
})
