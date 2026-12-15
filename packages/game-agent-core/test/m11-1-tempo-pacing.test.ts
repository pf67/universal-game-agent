import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { evaluateTacticalTempoPolicy } from '../src/kernel/tempo-pacing'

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

describe('m11-1 real-time tactical tempo pacing policy', () => {
  it('engages tactical pause before deep deliberation under high pressure with multi-candidate affordable actions', () => {
    const decision = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 1,
      hasPauseToggle: true,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 4,
      activeThreatCount: 2,
      imminentBreachRisk: false,
      availableResourceUnits: 14,
      minDeployableCost: 8,
      consecutivePauseToggleSteps: 0,
    })

    expect(decision.tempoMode).toBe('engage_tactical_pause')
    expect(decision.recommendedRoutingTier).toBe('tier1_reflex')
    expect(decision.advisoryDirective).toContain('pause toggle')

    const slowTimeDecision = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 1,
      hasPauseToggle: false,
      hasSlowTimeToggle: true,
      enabledCandidateCount: 3,
      activeThreatCount: 1,
      imminentBreachRisk: true,
      availableResourceUnits: 10,
      minDeployableCost: 10,
      consecutivePauseToggleSteps: 0,
    })
    expect(slowTimeDecision.tempoMode).toBe('engage_tactical_pause')
    expect(slowTimeDecision.advisoryDirective).toContain('slow-time toggle')
  })

  it('does NOT engage pause when resources are insufficient to deploy and no active skill is ready', () => {
    const decision = evaluateTacticalTempoPolicy({
      isPaused: false,
      hasPauseToggle: true,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 4,
      activeThreatCount: 3,
      imminentBreachRisk: false,
      availableResourceUnits: 4,
      minDeployableCost: 8,
      hasReadyActiveSkill: false,
      consecutivePauseToggleSteps: 0,
    })

    expect(decision.tempoMode).toBe('steady_cadence')
    expect(decision.recommendedRoutingTier).toBe('tier1_reflex')
  })

  it('enforces anti-pause-oscillation: while paused with executable deployments or skills, deliberates deeply instead of toggling pause off', () => {
    const afterPauseDecision = evaluateTacticalTempoPolicy({
      isPaused: true,
      hasPauseToggle: true,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 5,
      activeThreatCount: 3,
      imminentBreachRisk: true,
      availableResourceUnits: 12,
      minDeployableCost: 10,
      consecutivePauseToggleSteps: 1,
    })

    expect(afterPauseDecision.tempoMode).toBe('deliberate_while_paused')
    expect(afterPauseDecision.recommendedRoutingTier).toBe('tier2_deep')
    expect(afterPauseDecision.advisoryDirective).toContain('do not toggle pause')

    const readySkillPaused = evaluateTacticalTempoPolicy({
      isPaused: true,
      hasPauseToggle: true,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 1,
      activeThreatCount: 2,
      imminentBreachRisk: true,
      availableResourceUnits: 0,
      minDeployableCost: 8,
      hasReadyActiveSkill: true,
      consecutivePauseToggleSteps: 1,
    })
    expect(readySkillPaused.tempoMode).toBe('deliberate_while_paused')
    expect(readySkillPaused.recommendedRoutingTier).toBe('tier2_deep')
  })

  it('p0-2: prevents 0-resource & unknown/NaN/0-cost permanent pause deadlocks while honoring explicit free deployable actions', () => {
    const deadlockCases = [
      { label: '0 DP < 8 cost', availableResourceUnits: 0, minDeployableCost: 8 },
      { label: 'undefined minDeployableCost at DP=0', availableResourceUnits: 0, minDeployableCost: undefined },
      { label: 'NaN minDeployableCost at DP=0', availableResourceUnits: 0, minDeployableCost: Number.NaN },
      { label: '0 minDeployableCost without hasFreeDeployableAction', availableResourceUnits: 0, minDeployableCost: 0 },
      { label: 'negative minDeployableCost at DP=10', availableResourceUnits: 10, minDeployableCost: -4 },
      { label: 'undefined availableResourceUnits', availableResourceUnits: undefined, minDeployableCost: 8 },
    ]

    for (const tc of deadlockCases) {
      const res = evaluateTacticalTempoPolicy({
        isPaused: true,
        hasPauseToggle: true,
        hasSlowTimeToggle: false,
        enabledCandidateCount: 4,
        activeThreatCount: 2,
        imminentBreachRisk: true,
        availableResourceUnits: tc.availableResourceUnits,
        minDeployableCost: tc.minDeployableCost,
        hasReadyActiveSkill: false,
        consecutivePauseToggleSteps: 1,
      })
      expect(res.tempoMode, tc.label).toBe('resume_clock_execution')
      expect(res.recommendedRoutingTier, tc.label).toBe('tier1_reflex')
    }

    // Explicit `hasFreeDeployableAction: true` legitimately permits deliberation while paused at DP=0
    const explicitFree = evaluateTacticalTempoPolicy({
      isPaused: true,
      hasPauseToggle: true,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 3,
      activeThreatCount: 2,
      imminentBreachRisk: false,
      availableResourceUnits: 0,
      minDeployableCost: 0,
      hasFreeDeployableAction: true,
      hasReadyActiveSkill: false,
      consecutivePauseToggleSteps: 1,
    })
    expect(explicitFree.tempoMode).toBe('deliberate_while_paused')
    expect(explicitFree.recommendedRoutingTier).toBe('tier2_deep')
  })

  it('p1-4: never re-triggers slow-time toggle when already slowed (gameSpeedMultiplier < 1)', () => {
    // Already in 0.5x bullet-time with only slow-time toggle and non-breach high pressure -> steady_cadence (never toggle back to 1x!)
    const alreadySlowedSteady = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 0.5,
      hasPauseToggle: false,
      hasSlowTimeToggle: true,
      enabledCandidateCount: 4,
      activeThreatCount: 3,
      imminentBreachRisk: false,
      availableResourceUnits: 16,
      minDeployableCost: 8,
      consecutivePauseToggleSteps: 0,
    })
    expect(alreadySlowedSteady.tempoMode).not.toBe('engage_tactical_pause')
    expect(alreadySlowedSteady.tempoMode).toBe('steady_cadence')
    expect(alreadySlowedSteady.recommendedRoutingTier).toBe('tier2_fast')

    // Already in 0.5x bullet-time under imminent breach with only slow-time toggle -> emergency_fast_reflex (do NOT speed back up!)
    const alreadySlowedBreach = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 0.5,
      hasPauseToggle: false,
      hasSlowTimeToggle: true,
      enabledCandidateCount: 4,
      activeThreatCount: 3,
      imminentBreachRisk: true,
      availableResourceUnits: 16,
      minDeployableCost: 8,
      consecutivePauseToggleSteps: 0,
    })
    expect(alreadySlowedBreach.tempoMode).toBe('emergency_fast_reflex')
    expect(alreadySlowedBreach.recommendedRoutingTier).toBe('tier2_fast')

    // If a true full `hasPauseToggle` IS present while at 0.5x, engaging full pause IS still allowed
    const alreadySlowedWithFullPause = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 0.5,
      hasPauseToggle: true,
      hasSlowTimeToggle: true,
      enabledCandidateCount: 4,
      activeThreatCount: 3,
      imminentBreachRisk: true,
      availableResourceUnits: 16,
      minDeployableCost: 8,
      consecutivePauseToggleSteps: 0,
    })
    expect(alreadySlowedWithFullPause.tempoMode).toBe('engage_tactical_pause')
    expect(alreadySlowedWithFullPause.advisoryDirective).toContain('pause toggle')
  })

  it('prevents running-state pause oscillation when consecutivePauseToggleSteps >= 1', () => {
    const runningAfterToggle = evaluateTacticalTempoPolicy({
      isPaused: false,
      hasPauseToggle: true,
      hasSlowTimeToggle: true,
      enabledCandidateCount: 5,
      activeThreatCount: 3,
      imminentBreachRisk: false,
      availableResourceUnits: 16,
      minDeployableCost: 8,
      consecutivePauseToggleSteps: 1,
    })
    expect(runningAfterToggle.tempoMode).toBe('steady_cadence')
    expect(runningAfterToggle.recommendedRoutingTier).toBe('tier2_fast')

    const breachAfterToggle = evaluateTacticalTempoPolicy({
      isPaused: false,
      hasPauseToggle: true,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 5,
      activeThreatCount: 3,
      imminentBreachRisk: true,
      availableResourceUnits: 16,
      minDeployableCost: 8,
      consecutivePauseToggleSteps: 1,
    })
    expect(breachAfterToggle.tempoMode).toBe('emergency_fast_reflex')
    expect(breachAfterToggle.recommendedRoutingTier).toBe('tier2_fast')
  })

  it('degrades to emergency_fast_reflex (tier1_reflex / tier2_fast) on imminent breach when neither pause nor slow-time exists', () => {
    const fastBreachLowBranch = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 1,
      hasPauseToggle: false,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 2,
      activeThreatCount: 2,
      imminentBreachRisk: true,
      availableResourceUnits: 12,
      minDeployableCost: 8,
    })
    expect(fastBreachLowBranch.tempoMode).toBe('emergency_fast_reflex')
    expect(fastBreachLowBranch.recommendedRoutingTier).toBe('tier1_reflex')

    const fastBreachHighSpeed = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 2,
      hasPauseToggle: false,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 5,
      activeThreatCount: 4,
      imminentBreachRisk: true,
      availableResourceUnits: 20,
      minDeployableCost: 8,
    })
    expect(fastBreachHighSpeed.tempoMode).toBe('emergency_fast_reflex')
    expect(fastBreachHighSpeed.recommendedRoutingTier).toBe('tier1_reflex')

    const fastBreachMultiBranch = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 1,
      hasPauseToggle: false,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 5,
      activeThreatCount: 3,
      imminentBreachRisk: true,
      availableResourceUnits: 20,
      minDeployableCost: 8,
    })
    expect(fastBreachMultiBranch.tempoMode).toBe('emergency_fast_reflex')
    expect(fastBreachMultiBranch.recommendedRoutingTier).toBe('tier2_fast')
  })

  it('maintains steady_cadence in low-pressure running states and preserves I2 = 0 domain purity', () => {
    const calmDecision = evaluateTacticalTempoPolicy({
      isPaused: false,
      gameSpeedMultiplier: 1,
      hasPauseToggle: true,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 2,
      activeThreatCount: 1,
      imminentBreachRisk: false,
      availableResourceUnits: 15,
      minDeployableCost: 8,
    })
    expect(calmDecision.tempoMode).toBe('steady_cadence')
    expect(calmDecision.recommendedRoutingTier).toBe('tier1_reflex')

    const sourcePath = resolve(fileURLToPath(new URL('../src/kernel/tempo-pacing.ts', import.meta.url)))
    const sourceText = readFileSync(sourcePath, 'utf8').toLowerCase()
    for (const forbidden of FORBIDDEN_DOMAIN_IP_TERMS) {
      expect(sourceText).not.toContain(forbidden)
    }
  })
})
