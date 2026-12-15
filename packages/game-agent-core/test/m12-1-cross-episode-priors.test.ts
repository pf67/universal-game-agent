import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import {
  applyPositiveOutcomeCounterEvidence,
  buildCanonicalPriorIdentity,
  createCrossEpisodePriorLedger,
  deserializeCrossEpisodePriorLedger,
  distillEpisodeOutcomeToPriors,
  HARD_MAX_ADVISORY_CHARS,
  isSafeProceduralPriorSummary,
  normalizeCrossEpisodeMemoryMode,
  queryCrossEpisodePriorsForPrompt,
  recordEpisodePriorCandidate,
  resolveBoundedAdvisoryChars,
  sanitizePriorSummary,
  serializeCrossEpisodePriorLedger,
} from '../src/memory/cross-episode-priors'

const FORBIDDEN_DOMAIN_IP_TERMS = [
  'pokemon',
  'leafgreen',
  'firered',
  'trials of innocence',
  '无罪之庭',
  'hegemony',
  'arknights',
  '明日方舟',
]

describe('m12-1 cross-episode procedural priors and anti-hallucination quarantine', () => {
  it('enforces off / read-only / read-write mode gating cleanly', () => {
    expect(normalizeCrossEpisodeMemoryMode('off')).toBe('off')
    expect(normalizeCrossEpisodeMemoryMode('read')).toBe('read-only')
    expect(normalizeCrossEpisodeMemoryMode('read-only')).toBe('read-only')
    expect(normalizeCrossEpisodeMemoryMode('read_write')).toBe('read-write')
    expect(normalizeCrossEpisodeMemoryMode('read-write')).toBe('read-write')

    const base = createCrossEpisodePriorLedger('tactical-bench')
    const cand = {
      kind: 'dead_end_choice_trap' as const,
      sceneSignature: 'choice_gate_01',
      actionKey: 'click:end-turn',
      summary: 'Ending turn early causes immediate loss.',
      controlRole: 'button',
      riskTag: 'irreversible',
      consequence: 'bad_end',
    }

    const offWrite = recordEpisodePriorCandidate(base, cand, { mode: 'off', episodeIndex: 1, stepIndex: 4 })
    expect(offWrite.accepted).toBe(false)
    expect(offWrite.status).toBe('skipped_mode_gate')
    expect(offWrite.ledger.priors).toHaveLength(0)

    const roWrite = recordEpisodePriorCandidate(base, cand, { mode: 'read-only', episodeIndex: 1, stepIndex: 4 })
    expect(roWrite.accepted).toBe(false)
    expect(roWrite.status).toBe('skipped_mode_gate')
    expect(roWrite.ledger.priors).toHaveLength(0)

    const rwWrite = recordEpisodePriorCandidate(base, cand, { mode: 'read-write', episodeIndex: 1, stepIndex: 4 })
    expect(rwWrite.accepted).toBe(true)
    expect(rwWrite.status).toBe('inserted')
    expect(rwWrite.ledger.priors).toHaveLength(1)
    expect(rwWrite.ledger.priors[0]!.summary).toContain('Avoid button click:end-turn')

    const offQuery = queryCrossEpisodePriorsForPrompt(rwWrite.ledger, {
      mode: 'off',
      sceneSignature: 'choice_gate_01',
    })
    expect(offQuery.promptBlock).toBe('')
    expect(offQuery.selectedPriors).toHaveLength(0)

    const roQuery = queryCrossEpisodePriorsForPrompt(rwWrite.ledger, {
      mode: 'read-only',
      sceneSignature: 'choice_gate_01',
    })
    expect(roQuery.promptBlock).toContain('[Cross-Episode Procedural Priors]')
    expect(roQuery.promptBlock).toContain('AVOID_TRAP')
    expect(roQuery.promptBlock).toContain('click:end-turn')
    expect(roQuery.selectedPriors).toHaveLength(1)
  })

  it('p1-5 & p1-2: decays 0.90 trap to 0.30 on first positive counter-evidence (retained), evicts on second, preserves positive affordances, and blocks winning episode from re-inserting falsified trap', () => {
    let ledger = createCrossEpisodePriorLedger('branching-trial-bench')

    // Record dead-end trap at exact confidence 0.90 + a positive verified_ui_affordance on same action
    const ep1 = distillEpisodeOutcomeToPriors(
      ledger,
      {
        episodeIndex: 1,
        outcome: 'bad_end',
        candidates: [
          {
            kind: 'dead_end_choice_trap',
            sceneSignature: 'modal_fork_alpha',
            actionKey: 'select:option#2',
            controlRole: 'option',
            riskTag: 'dead_end',
            consequence: 'bad_end',
            confidence: 0.90,
            avoidanceWeight: 0.90,
            stepIndex: 12,
          },
          {
            kind: 'verified_ui_affordance',
            sceneSignature: 'modal_fork_alpha',
            actionKey: 'click:top-right-close',
            controlRole: 'icon',
            riskTag: 'verified_dismiss',
            consequence: 'modal_dismissed',
            confidence: 0.85,
            uiChangedCount: 3,
            stepIndex: 5,
          },
        ],
      },
      { mode: 'read-write' },
    )
    ledger = ep1.ledger
    expect(ep1.acceptedCount).toBe(2)
    expect(ledger.priors).toHaveLength(2)

    // Stale episode (episodeIndex 0 < lastVerifiedEpisode 1) MUST NOT decay newer trap
    const staleDecay = applyPositiveOutcomeCounterEvidence(ledger, {
      mode: 'read-write',
      sceneSignature: 'modal_fork_alpha',
      actionKey: 'select:option#2',
      advancedProgress: true,
      episodeIndex: 0,
      stepIndex: 1,
    })
    expect(staleDecay.decayedPriorIds).toHaveLength(0)
    expect(staleDecay.evictedPriorIds).toHaveLength(0)

    // Step 1 counter-evidence (`0.90 * 0.5 - 0.15 = 0.30 >= 0.25`): MUST retain with exact confidence 0.30!
    const decay1 = applyPositiveOutcomeCounterEvidence(ledger, {
      mode: 'read-write',
      sceneSignature: 'modal_fork_alpha',
      actionKey: 'select:option#2',
      advancedProgress: true,
      episodeIndex: 2,
      stepIndex: 18,
    })
    expect(decay1.decayedPriorIds).toHaveLength(1)
    expect(decay1.evictedPriorIds).toHaveLength(0)
    const retainedTrap = decay1.ledger.priors.find(p => p.kind === 'dead_end_choice_trap')
    expect(retainedTrap).toBeDefined()
    expect(retainedTrap!.confidence).toBeCloseTo(0.30, 4)
    expect(retainedTrap!.contradictions).toBe(1)
    ledger = decay1.ledger

    // Positive affordance MUST NOT be decayed by positive counter-evidence on its own action
    const affordanceCheck = applyPositiveOutcomeCounterEvidence(ledger, {
      mode: 'read-write',
      sceneSignature: 'modal_fork_alpha',
      actionKey: 'click:top-right-close',
      advancedProgress: true,
      episodeIndex: 2,
      stepIndex: 19,
    })
    expect(affordanceCheck.decayedPriorIds).toHaveLength(0)
    expect(affordanceCheck.evictedPriorIds).toHaveLength(0)

    // Step 2 counter-evidence (`0.30 * 0.5 - 0.15 = 0.00 < 0.25`): MUST evict completely!
    const decay2 = applyPositiveOutcomeCounterEvidence(ledger, {
      mode: 'read-write',
      sceneSignature: 'modal_fork_alpha',
      actionKey: 'select:option#2',
      advancedProgress: true,
      episodeIndex: 3,
      stepIndex: 20,
    })
    expect(decay2.evictedPriorIds).toHaveLength(1)
    expect(decay2.ledger.priors.some(p => p.kind === 'dead_end_choice_trap')).toBe(false)
    ledger = decay2.ledger

    // `P1-2`: Winning episode that ALSO carries an earlier trap candidate for the same action MUST NOT re-insert it!
    const winRes = distillEpisodeOutcomeToPriors(
      ledger,
      {
        episodeIndex: 4,
        outcome: 'win',
        candidates: [
          {
            kind: 'dead_end_choice_trap',
            sceneSignature: 'modal_fork_alpha',
            actionKey: 'select:option#2',
            controlRole: 'option',
            riskTag: 'dead_end',
            consequence: 'bad_end',
            confidence: 0.85,
          },
        ],
        positiveTransitions: [
          { sceneSignature: 'modal_fork_alpha', actionKey: 'select:option#2', stepIndex: 14, advancedProgress: true },
        ],
      },
      { mode: 'read-write' },
    )
    expect(winRes.acceptedCount).toBe(0)
    expect(winRes.ledger.priors.some(p => p.kind === 'dead_end_choice_trap')).toBe(false)

    // `P1-C`: Same-episode positive progress on specific scene (`stage_01`, `click:end-turn`) MUST also suppress
    // a wildcard `sceneSignature: '*'` negative (`polarity: 'avoid'`) tempo rule for the same action!
    const wildcardSuppressed = distillEpisodeOutcomeToPriors(
      ledger,
      {
        episodeIndex: 5,
        outcome: 'ongoing',
        candidates: [
          {
            kind: 'tempo_or_resource_rule',
            polarity: 'avoid',
            sceneSignature: '*',
            actionKey: 'click:end-turn',
            controlRole: 'button',
            riskTag: 'early_turn_end',
            consequence: 'turn_wasted',
            confidence: 0.8,
          },
        ],
        positiveTransitions: [
          { sceneSignature: 'stage_01', actionKey: 'click:end-turn', stepIndex: 9, advancedProgress: true },
        ],
      },
      { mode: 'read-write' },
    )
    expect(wildcardSuppressed.acceptedCount).toBe(0)
    expect(wildcardSuppressed.ledger.priors.some(p => p.actionKey === 'click:end-turn')).toBe(false)
  })

  it('p0-1: blocks free-text spoilers, CJK dialogue, untrusted controlRole/riskTag/actionKey, and ephemeral IDs across write & deserialization', () => {
    const ledger = createCrossEpisodePriorLedger('avg-quarantine-bench')

    const unsafeSummaries = [
      '守卫：真正的凶手是管家。',
      '「我是幕后主使」',
      '最终结局中管家背叛了所有人。',
      '【Clerk】You forgot to inspect the hidden ledger before noon!',
      'Guard: "Never trust the northern magistrate."',
      'Line one.\nLine two.',
      'Click button e42 in place-003 at domscope-rev-deadbeef.',
    ]

    for (const raw of unsafeSummaries) {
      expect(sanitizePriorSummary(raw).accepted, raw).toBe(false)
      expect(isSafeProceduralPriorSummary(raw)).toBe(false)
      const res = recordEpisodePriorCandidate(
        ledger,
        {
          kind: 'verified_ui_affordance',
          sceneSignature: 'hub_menu',
          actionKey: 'click:top-right-close',
          summary: raw,
          controlRole: 'button',
          riskTag: 'verified_dismiss',
          consequence: 'modal_dismissed',
          uiChangedCount: 3,
        },
        { mode: 'read-write', episodeIndex: 1, stepIndex: 2 },
      )
      expect(res.accepted).toBe(false)
      expect(res.ledger.priors).toHaveLength(0)
    }

    // Untrusted `controlRole: '【守卫】钥匙在地下室'` MUST be rejected
    const badRole = recordEpisodePriorCandidate(
      ledger,
      {
        kind: 'dead_end_choice_trap',
        sceneSignature: 'hall_01',
        actionKey: 'click:button#1',
        controlRole: '【守卫】钥匙在地下室',
        riskTag: 'dead_end',
        consequence: 'bad_end',
      },
      { mode: 'read-write', episodeIndex: 1 },
    )
    expect(badRole.accepted).toBe(false)
    expect(badRole.status).toBe('rejected_untrusted_field')

    // Untrusted ephemeral `riskTag: 'e42'` MUST be rejected
    const badRisk = recordEpisodePriorCandidate(
      ledger,
      {
        kind: 'dead_end_choice_trap',
        sceneSignature: 'hall_01',
        actionKey: 'click:button#1',
        controlRole: 'button',
        riskTag: 'e42',
        consequence: 'bad_end',
      },
      { mode: 'read-write', episodeIndex: 1 },
    )
    expect(badRisk.accepted).toBe(false)
    expect(badRisk.status).toBe('rejected_untrusted_field')

    // Underscore-smuggled spoiler `click:the_butler_is_the_killer`, free-prose, CJK, and ephemeral `actionKey`s MUST be rejected (`P0-1`)
    const badActionKeys = [
      'click:the_butler_is_the_killer',
      'click:pull-crimson-lever',
      'click:守卫说钥匙在地下室',
      'click:"pull lever"',
      'click:e42',
      'click:ov1',
      `click:${'a'.repeat(45)}`,
    ]
    for (const ak of badActionKeys) {
      const res = recordEpisodePriorCandidate(
        ledger,
        {
          kind: 'dead_end_choice_trap',
          sceneSignature: 'hall_01',
          actionKey: ak,
          controlRole: 'button',
          riskTag: 'dead_end',
          consequence: 'bad_end',
        },
        { mode: 'read-write', episodeIndex: 1 },
      )
      expect(res.accepted, ak).toBe(false)
    }

    // `P1-2`: Opposite polarity (`prefer` 0.90 meeting `avoid` 0.10) MUST hedge confidence & keep `prefer`, NEVER boost/flip to `avoid`!
    let tempoLedger = createCrossEpisodePriorLedger('polarity-hedge-bench')
    tempoLedger = recordEpisodePriorCandidate(
      tempoLedger,
      {
        kind: 'tempo_or_resource_rule',
        polarity: 'prefer',
        sceneSignature: 'grid_stage_01',
        actionKey: 'toggle:pause-toggle',
        controlRole: 'toggle',
        riskTag: 'none',
        consequence: 'tempo_stabilized',
        confidence: 0.90,
      },
      { mode: 'read-write', episodeIndex: 1, stepIndex: 5 },
    ).ledger
    expect(tempoLedger.priors[0]!.polarity).toBe('prefer')
    expect(tempoLedger.priors[0]!.confidence).toBeCloseTo(0.90, 4)

    const oppositeAttempt = recordEpisodePriorCandidate(
      tempoLedger,
      {
        kind: 'tempo_or_resource_rule',
        polarity: 'avoid',
        sceneSignature: 'grid_stage_01',
        actionKey: 'toggle:pause-toggle',
        controlRole: 'toggle',
        riskTag: 'zero_resource_stall',
        consequence: 'resource_stall',
        confidence: 0.10,
      },
      { mode: 'read-write', episodeIndex: 2, stepIndex: 8 },
    )
    expect(oppositeAttempt.accepted).toBe(true)
    expect(oppositeAttempt.ledger.priors).toHaveLength(1)
    expect(oppositeAttempt.ledger.priors[0]!.polarity).toBe('prefer')
    expect(oppositeAttempt.ledger.priors[0]!.confidence).toBeCloseTo(0.85, 4)
    expect(oppositeAttempt.ledger.priors[0]!.contradictions).toBe(1)

    // Valid whitelisted procedural affordance IS accepted with synthesized template summary
    const validRes = recordEpisodePriorCandidate(
      ledger,
      {
        kind: 'verified_ui_affordance',
        sceneSignature: 'hub_menu',
        actionKey: 'click:top-right-close',
        controlRole: 'icon',
        riskTag: 'verified_dismiss',
        consequence: 'modal_dismissed',
        uiChangedCount: 3,
      },
      { mode: 'read-write', episodeIndex: 1, stepIndex: 7 },
    )
    expect(validRes.accepted).toBe(true)
    expect(validRes.ledger.priors[0]!.summary).toBe('Verified icon affordance click:top-right-close (effect=modal_dismissed)')
  })

  it('p0-2: prevents 81-char prefix sceneSignature collisions and matches counter-evidence isomorphically', () => {
    const prefix81 = 's'.repeat(81)
    const sceneA = `${prefix81}_branch_a`
    const sceneB = `${prefix81}_branch_b`
    expect(sceneA.length).toBeLessThanOrEqual(96)
    expect(sceneB.length).toBeLessThanOrEqual(96)

    const idA = buildCanonicalPriorIdentity('dead_end_choice_trap', sceneA, 'select:option#1')
    const idB = buildCanonicalPriorIdentity('dead_end_choice_trap', sceneB, 'select:option#1')
    expect(idA).toBeDefined()
    expect(idB).toBeDefined()
    expect(idA!.priorId).not.toBe(idB!.priorId)

    let ledger = createCrossEpisodePriorLedger('prefix-collision-bench')
    ledger = recordEpisodePriorCandidate(
      ledger,
      {
        kind: 'dead_end_choice_trap',
        sceneSignature: sceneA,
        actionKey: 'select:option#1',
        controlRole: 'option',
        riskTag: 'dead_end',
        consequence: 'bad_end',
        confidence: 0.6,
      },
      { mode: 'read-write', episodeIndex: 1, stepIndex: 3 },
    ).ledger
    ledger = recordEpisodePriorCandidate(
      ledger,
      {
        kind: 'dead_end_choice_trap',
        sceneSignature: sceneB,
        actionKey: 'select:option#1',
        controlRole: 'option',
        riskTag: 'dead_end',
        consequence: 'bad_end',
        confidence: 0.8,
      },
      { mode: 'read-write', episodeIndex: 1, stepIndex: 4 },
    ).ledger

    // Both 90-char scenes coexist independently without colliding!
    expect(ledger.priors).toHaveLength(2)

    // Positive counter-evidence on sceneA evicts ONLY sceneA, leaving sceneB untouched!
    const res = applyPositiveOutcomeCounterEvidence(ledger, {
      mode: 'read-write',
      sceneSignature: sceneA,
      actionKey: 'select:option#1',
      advancedProgress: true,
      episodeIndex: 2,
      stepIndex: 5,
    })
    expect(res.evictedPriorIds).toEqual([idA!.priorId])
    expect(res.ledger.priors).toHaveLength(1)
    expect(res.ledger.priors[0]!.sceneSignature).toBe(sceneB)
  })

  it('p1-3: enforces 480-char hard cap against 1000/Infinity/NaN, never cuts mid-line, and returns defensive clones of selectedPriors', () => {
    expect(resolveBoundedAdvisoryChars(1000)).toBe(HARD_MAX_ADVISORY_CHARS)
    expect(resolveBoundedAdvisoryChars(Number.POSITIVE_INFINITY)).toBe(HARD_MAX_ADVISORY_CHARS)
    expect(resolveBoundedAdvisoryChars(Number.NaN)).toBe(HARD_MAX_ADVISORY_CHARS)
    expect(resolveBoundedAdvisoryChars(-50)).toBe(HARD_MAX_ADVISORY_CHARS)

    let ledger = createCrossEpisodePriorLedger('budget-480-bench', { maxPriors: 32 })
    for (let i = 1; i <= 12; i++) {
      ledger = recordEpisodePriorCandidate(
        ledger,
        {
          kind: 'tempo_or_resource_rule',
          polarity: 'avoid',
          sceneSignature: 'grid_stage_02',
          actionKey: `click:button#${i}`,
          controlRole: 'toggle',
          riskTag: 'zero_resource_stall',
          consequence: 'resource_stall',
          confidence: 0.85,
        },
        { mode: 'read-write', episodeIndex: 1, stepIndex: i },
      ).ledger
    }

    for (const bypassBudget of [1000, Number.POSITIVE_INFINITY, Number.NaN]) {
      const q = queryCrossEpisodePriorsForPrompt(ledger, {
        mode: 'read-only',
        sceneSignature: 'grid_stage_02',
        maxChars: bypassBudget,
        maxItems: 12,
      })
      expect(q.charCount).toBeLessThanOrEqual(480)
      expect(q.promptBlock.length).toBe(q.charCount)
      for (const line of q.promptBlock.split('\n').slice(1)) {
        expect(line.startsWith('- [TEMPO_AVOID]')).toBe(true)
        expect(line.endsWith('effect=resource_stall)')).toBe(true)
      }
      // Mutating returned `selectedPriors` MUST NOT mutate internal ledger entries!
      q.selectedPriors[0]!.confidence = 0
      expect(ledger.priors[0]!.confidence).toBe(0.85)
    }

    // `P1-01`: Even if an in-memory ledger entry's `summary` & `updatedAt` are tampered directly,
    // `queryCrossEpisodePriorsForPrompt` MUST return re-synthesized template `summary` & valid ISO `updatedAt`!
    const tamperedInMemory = structuredClone(ledger)
    tamperedInMemory.priors[0]!.summary = '【守卫】真正的凶手藏在密室里'
    tamperedInMemory.priors[0]!.updatedAt = '【守卫】偷渡时间戳剧情'
    const purifiedRead = queryCrossEpisodePriorsForPrompt(tamperedInMemory, {
      mode: 'read-only',
      sceneSignature: 'grid_stage_02',
    })
    expect(purifiedRead.selectedPriors.length).toBeGreaterThan(0)
    expect(purifiedRead.selectedPriors[0]!.summary).toBe(
      `Avoid tempo/resource trap ${tamperedInMemory.priors[0]!.actionKey} (risk=zero_resource_stall, effect=resource_stall)`,
    )
    expect(purifiedRead.selectedPriors[0]!.updatedAt).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/)

    // `P1`: Runtime-forged non-whitelisted `kind` or `polarity` MUST be rejected on direct write AND dropped on read!
    const forgedKindWrite = recordEpisodePriorCandidate(
      ledger,
      {
        kind: '【守卫】偷渡类型' as unknown as 'dead_end_choice_trap',
        sceneSignature: 'grid_stage_02',
        actionKey: 'click:button#1',
        controlRole: 'button',
        riskTag: 'dead_end',
        consequence: 'bad_end',
      },
      { mode: 'read-write', episodeIndex: 2 },
    )
    expect(forgedKindWrite.accepted).toBe(false)
    expect(forgedKindWrite.status).toBe('rejected_untrusted_field')

    const forgedPolarityWrite = recordEpisodePriorCandidate(
      ledger,
      {
        kind: 'tempo_or_resource_rule',
        polarity: '【守卫】偷渡极性' as unknown as 'avoid',
        sceneSignature: 'grid_stage_02',
        actionKey: 'click:button#1',
        controlRole: 'button',
        riskTag: 'none',
        consequence: 'none',
      },
      { mode: 'read-write', episodeIndex: 2 },
    )
    expect(forgedPolarityWrite.accepted).toBe(false)
    expect(forgedPolarityWrite.status).toBe('rejected_untrusted_field')

    const forgedInMemory = structuredClone(ledger)
    forgedInMemory.priors = [
      {
        ...forgedInMemory.priors[0]!,
        kind: '【守卫】偷渡类型' as unknown as 'dead_end_choice_trap',
      },
    ]
    const forgedRead = queryCrossEpisodePriorsForPrompt(forgedInMemory, {
      mode: 'read-only',
      sceneSignature: 'grid_stage_02',
    })
    expect(forgedRead.selectedPriors).toEqual([])
    expect(forgedRead.promptBlock).toBe('')
  })

  it('p1-1 & p1-4: rejects cross-domainScopeId loads, re-normalizes Click:Exit for counter-evidence, enforces maxLength(256), and safely drops tampered entries', () => {
    let ledger = createCrossEpisodePriorLedger('scope-alpha', { nowIso: '2026-12-13T00:00:00.000Z' })
    ledger = recordEpisodePriorCandidate(
      ledger,
      {
        kind: 'verified_ui_affordance',
        sceneSignature: '*',
        actionKey: 'click:pause-toggle',
        controlRole: 'toggle',
        riskTag: 'none',
        consequence: 'tempo_stabilized',
        uiChangedCount: 4,
      },
      { mode: 'read-write', episodeIndex: 2, stepIndex: 10, nowIso: '2026-12-13T00:00:00.000Z' },
    ).ledger

    const serialized = serializeCrossEpisodePriorLedger(ledger)
    const parsed = deserializeCrossEpisodePriorLedger(serialized, 'scope-alpha')
    expect(parsed.ok).toBe(true)
    expect(parsed.droppedEntriesCount).toBe(0)
    expect(parsed.ledger).toEqual(ledger)

    // Cross-domainScopeId rejection (`P1-1`)
    const wrongDomain = deserializeCrossEpisodePriorLedger(serialized, 'scope-beta')
    expect(wrongDomain.ok).toBe(false)
    expect(wrongDomain.error).toBe('domain_scope_mismatch')
    expect(wrongDomain.ledger.domainScopeId).toBe('scope-beta')
    expect(wrongDomain.ledger.priors).toEqual([])

    // `P1-B`: Over-120-char `domainScopeId`s sharing the first 120 chars MUST NOT collide on `expectedDomainScopeId`!
    const longPrefix120 = 'd'.repeat(120)
    const longScopeA = `${longPrefix120}_alpha`
    const longScopeB = `${longPrefix120}_beta`
    const longLedgerA = createCrossEpisodePriorLedger(longScopeA, { nowIso: '2026-12-13T00:00:00.000Z' })
    const longLedgerB = createCrossEpisodePriorLedger(longScopeB, { nowIso: '2026-12-13T00:00:00.000Z' })
    expect(longLedgerA.domainScopeId.length).toBeLessThanOrEqual(120)
    expect(longLedgerA.domainScopeId).not.toBe(longLedgerB.domainScopeId)
    const longSerializedA = serializeCrossEpisodePriorLedger(longLedgerA)
    expect(deserializeCrossEpisodePriorLedger(longSerializedA, longScopeA).ok).toBe(true)
    const longCrossLoad = deserializeCrossEpisodePriorLedger(longSerializedA, longScopeB)
    expect(longCrossLoad.ok).toBe(false)
    expect(longCrossLoad.error).toBe('domain_scope_mismatch')

    // Mixed-case persisted `'Click:Panel-Close'` is re-normalized to `'click:panel-close'` and hit by lowercase counter-evidence!
    const mixedCaseRaw = JSON.stringify({
      schemaVersion: 'cross-episode-priors.v1',
      domainScopeId: 'scope-alpha',
      episodeCount: 1,
      maxPriors: 32,
      updatedAt: '2026-12-13T00:00:00.000Z',
      priors: [
        {
          priorId: 'cep-stale-old-id',
          kind: 'dead_end_choice_trap',
          polarity: 'avoid',
          sceneSignature: 'Lobby_Main',
          actionKey: 'Click:Panel-Close',
          summary: 'Avoid button click panel close',
          controlRole: 'button',
          riskTag: 'dead_end',
          consequence: 'bad_end',
          confidence: 0.6,
          confirmations: 1,
          contradictions: 0,
          lastVerifiedEpisode: 1,
          lastVerifiedStep: 2,
          updatedAt: '2026-12-13T00:00:00.000Z',
        },
        // Tampered underscore-spoiler actionKey MUST be dropped during deserialization!
        {
          priorId: 'cep-tampered-key',
          kind: 'dead_end_choice_trap',
          polarity: 'avoid',
          sceneSignature: 'lobby_main',
          actionKey: 'click:the_butler_is_the_killer',
          summary: 'Avoid button',
          controlRole: 'button',
          riskTag: 'dead_end',
          consequence: 'bad_end',
          confidence: 0.9,
          confirmations: 1,
          contradictions: 0,
          lastVerifiedEpisode: 1,
          lastVerifiedStep: 3,
          updatedAt: '2026-12-13T00:00:00.000Z',
        },
      ],
    })
    const loadedMixed = deserializeCrossEpisodePriorLedger(mixedCaseRaw, 'scope-alpha')
    expect(loadedMixed.ok).toBe(true)
    expect(loadedMixed.droppedEntriesCount).toBe(1)
    expect(loadedMixed.ledger.priors).toHaveLength(1)
    expect(loadedMixed.ledger.priors[0]!.sceneSignature).toBe('lobby_main')
    expect(loadedMixed.ledger.priors[0]!.actionKey).toBe('click:panel-close')

    const counterHit = applyPositiveOutcomeCounterEvidence(loadedMixed.ledger, {
      mode: 'read-write',
      sceneSignature: 'lobby_main',
      actionKey: 'click:panel-close',
      advancedProgress: true,
      episodeIndex: 2,
      stepIndex: 6,
    })
    expect(counterHit.evictedPriorIds).toHaveLength(1)
    expect(counterHit.ledger.priors).toHaveLength(0)

    // Oversized array (> 256 priors) rejected by Valibot `maxLength(256)` (`P1-4`)
    const hugePriors = Array.from({ length: 260 }, (_, idx) => ({
      ...ledger.priors[0]!,
      priorId: `cep-${idx}`,
      actionKey: `click:button#${idx + 1}`,
    }))
    const tooMany = deserializeCrossEpisodePriorLedger(
      JSON.stringify({ ...ledger, priors: hugePriors }),
      'scope-alpha',
    )
    expect(tooMany.ok).toBe(false)
    expect(tooMany.ledger.priors).toEqual([])

    // Corrupted JSON -> safe fallback empty ledger
    const broken = deserializeCrossEpisodePriorLedger('{not valid json!!!', 'fallback-scope')
    expect(broken.ok).toBe(false)
    expect(broken.error).toBe('malformed_json')
    expect(broken.ledger.domainScopeId).toBe('fallback-scope')

    // `P1-02`: Non-ISO-8601 spoiler smuggled into `nowIso` / `updatedAt` MUST be neutralized on write & rejected on deserialize!
    const spoiledTimestampLedger = createCrossEpisodePriorLedger('scope-alpha', {
      nowIso: '【守卫】真正的凶手在地下室',
    })
    expect(spoiledTimestampLedger.updatedAt).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/)
    const spoiledWrite = recordEpisodePriorCandidate(
      spoiledTimestampLedger,
      {
        kind: 'verified_ui_affordance',
        sceneSignature: 'hub_menu',
        actionKey: 'click:top-right-close',
        controlRole: 'icon',
        riskTag: 'verified_dismiss',
        consequence: 'modal_dismissed',
        uiChangedCount: 2,
      },
      { mode: 'read-write', episodeIndex: 1, nowIso: 'The butler betrayed everyone!' },
    )
    expect(spoiledWrite.accepted).toBe(true)
    expect(spoiledWrite.ledger.priors[0]!.updatedAt).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/)

    const tamperedTimestampJson = JSON.stringify({
      ...spoiledWrite.ledger,
      updatedAt: 'The butler betrayed everyone!',
    })
    const rejectedTs = deserializeCrossEpisodePriorLedger(tamperedTimestampJson, 'scope-alpha')
    expect(rejectedTs.ok).toBe(false)
    expect(rejectedTs.error).toBe('schema_validation_failed')
  })

  it('maintains I2 = 0 domain purity in cross-episode-priors.ts', () => {
    const srcPath = resolve(fileURLToPath(new URL('../src/memory/cross-episode-priors.ts', import.meta.url)))
    const content = readFileSync(srcPath, 'utf8').toLowerCase()
    for (const term of FORBIDDEN_DOMAIN_IP_TERMS) {
      expect(content).not.toContain(term)
    }
  })
})
