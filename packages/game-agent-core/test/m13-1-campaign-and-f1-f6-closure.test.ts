import type {
  AgentModelAdapter,
  AgentToolDispatchReceipt,
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiDiff,
  CampaignCheckpointBundle,
  GameKnowledgePack,
  KnowledgeVerificationProof,
  LeadLedgerState,
} from '../src/index'

import { describe, expect, it } from 'vitest'

import * as v from 'valibot'

import {
  advanceObjectiveTreeOnStep,
  advanceProgressRatchet,
  agentToolCapability,
  agentToolInspectCapability,
  applyPlannerSubgoals,
  applyValidatedCuratorPatch,
  arbitrateCampaignObjectives,
  assertPersistentMemoryProvenanceEligibility,
  buildCanonicalStateGraphActionSignature,
  buildSemanticObservationSketch,
  canonicalEntityMatchesPrerequisite,
  canResolveLeadWithCertifiedSubgoal,
  classifyCampaignTerminalTransition,
  computeCanonicalInteractionTombstoneIdentity,
  computeCanonicalLeadTaskSemanticKey,
  computeCanonicalLeadTombstoneIdentity,
  computeCanonicalRuleSemanticDigest,
  computeCanonicalSkillSemanticDigest,
  computeDomSceneScopeKey,
  computeKnowledgeVerificationProofCanonicalDigest,
  computePersistentPayloadIntegritySha256,
  computePrerequisiteStateVersion,
  computeTuningHash,
  computeVerifiedDirectedRemainingDistance,
  createAgentModelAdapterRegistry,
  createAgentToolAdapterRegistry,
  createAtomicSurfaceToolAdapters,
  createAutonomousCampaignRunPolicy,
  createCampaignBudgetState,
  createCampaignCoordinatorState,
  createEmptyPersistentGameMemory,
  createGenericEntityTable,
  createGenericMemoryLedger,
  createGenericVisualPlaceMemory,
  createInitialHeartbeatTrackerState,
  createLeaseHydratedObjectiveNode,
  createMilestoneTombstone,
  createObjectiveTreeState,
  createProgressLeaseState,
  createProgressRatchetState,
  createReflectionSupervisorState,
  createSkillRegistry,
  createTimelineMemoryState,
  createUnifiedStateGraph,
  DEFAULT_EPISTEMIC_POLICY,
  DEFAULT_PREREQ_STATE_VERSION,
  DEFAULT_RUN_POLICY,
  deriveChildKnowledgeProvenance,
  detectCertifiedMacroMilestone,
  evaluateAndRenewProgressLeaseOnActiveStep,
  evaluateMilestoneTombstoneSuppression,
  evaluateSemanticPredicate,
  executeClosedLoopSkill,
  extractObservedDialogueEnumeration,
  extractObservedOptionsBySubject,
  forkKernelContinuationSnapshot,
  formatObjectiveTreeInSlot,
  hasVerifiedSafeAnchorEvidence,
  hydrateSessionFromPersistentMemory,
  invokeDynamicAtomicTool,
  isMilestoneActiveInCurrentWorldline,
  isProvenanceEligibleForPersistence,
  isStrongMilestonePredicate,
  isValidKnowledgeVerificationProof,
  isWeakEscapeMilestonePredicate,
  mergeKnowledgeProvenance,
  mergeSessionIntoPersistentMemory,
  normalizeCanonicalUnicodeEntitySlug,
  normalizeEntityKey,
  normalizeSemanticSubjectSlug,
  PersistentGameMemoryPayloadSchema,
  queryUnifiedStateGraphTopology,
  reconcileRestoredCampaignCheckpointBundle,
  recordCampaignBudgetExpenditure,
  recordMacroOutcome,
  recordSkillOutcome,
  recordStateGraphActionBinding,
  recordStateGraphScene,
  recordStateGraphTransition,
  recordStepAndMaybeScheduleReflection,
  recordVisualPlace,
  resolveCanonicalObjectiveSpecScopeKey,
  resolveCanonicalSpatialLocationIdentity,
  resolveEffectiveSessionGoal,
  resolveEpistemicPolicy,
  resolveRunPolicy,
  resolveRuntimeTuning,
  resolveStateGraphActionBinding,
  resumeSuspendedSubgoal,
  rollbackTombstonesToCheckpoint,
  rollbackWorldlineProgress,
  runAtomicGameAgentSession,
  snapshotWorldlineProgress,
  synthesizeAutonomousObjectiveIfNeeded,
  upsertEntityRecord,
  upsertLearnedMacro,
  upsertLearnedRule,
  upsertMilestoneTombstone,
  upsertSkillSpec,
  wakeupBlockedLeadsFromEntities,
} from '../src/index'

import * as corePublicExports from '../src/index'

function makeUiDiff(changed: boolean): AtomicUiDiff {
  return {
    changed,
    addedElements: [],
    removedElements: [],
    changedElements: [],
    addedTextSnippets: [],
    removedTextSnippets: [],
  }
}

function makeDummyObs(overrides?: Partial<AtomicSurfaceObservation>): AtomicSurfaceObservation {
  return {
    observationId: 'obs-m13-1',
    surfaceHash: 'rev-13011301',
    viewport: { width: 800, height: 600 },
    hasCanvas: false,
    hasActiveDialog: false,
    visibleTextBlocks: [],
    elements: [],
    capturedAt: '2026-12-14T00:00:00.000Z',
    evidenceRefs: [],
    ...overrides,
  }
}

describe('m13-1 campaign survival skeleton and F1-F6 short-horizon structural closure', () => {
  it('supports 63-step continuous directed navigation via ProgressLease + survival preemption suspension/resume with 0 dead_end demotions, while rejecting all 5 lease-extension cheats (F2 + F3)', () => {
    // Build a strictly directed 9-waypoint topology (`sector-0 -> sector-1 -> ... -> sector-8`)
    // plus a one-way drop (`sector-3 -> lower_pit`) with NO reverse edge back to `sector-3`.
    let graph = createUnifiedStateGraph()
    for (let i = 0; i < 8; i++) {
      graph = recordStateGraphTransition(graph, {
        fromSceneKey: `sector-${i}`,
        toSceneKey: `sector-${i + 1}`,
        actionSig: 'press_key right',
        uiChanged: true,
        stepIndex: 1,
      })
    }
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'sector-3',
      toSceneKey: 'lower_pit',
      actionSig: 'press_key down',
      uiChanged: true,
      stepIndex: 1,
    })

    // Directed BFS invariant: `sector-0 -> sector-8` is 8 hops; `lower_pit -> sector-3` is `undefined` (never invents reverse edge!)
    expect(computeVerifiedDirectedRemainingDistance({
      fromNodeKey: 'sector-0',
      targetNodeKey: 'sector-8',
      stateGraph: graph,
    })).toBe(8)
    expect(computeVerifiedDirectedRemainingDistance({
      fromNodeKey: 'lower_pit',
      targetNodeKey: 'sector-3',
      stateGraph: graph,
    })).toBeUndefined()

    let leads: LeadLedgerState = {
      revision: 1,
      leads: {
        distant_seal: {
          leadId: 'distant_seal',
          kind: 'locked_obstacle',
          title: 'Deliver Conduit Core to Sector 8 Gate',
          evidenceQuote: 'The far eastern gate awaits the Conduit Core.',
          sourceSceneKey: 'sector-0',
          targetSceneHint: 'sector-8',
          requiredPrerequisite: 'Conduit Core',
          status: 'actionable',
          priority: 10,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
      },
    }

    // Synthesize P0 backtrack goal at step 1 (initial budget = 18 steps, far shorter than 63-step journey!)
    const initialSynth = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: { rootGoal: 'Complete expedition', revision: 1, subgoals: [] },
      leadLedger: leads,
      stateGraph: graph,
      observation: makeDummyObs(),
      currentSceneKey: 'sector-0',
      promptMode: 'v3.2',
      stepIndex: 1,
    })
    expect(initialSynth.synthesisTier).toBe('P0_unlocked_backtrack')
    const navObjId = initialSynth.synthesizedObjectiveId!
    expect(initialSynth.objectiveTree.subgoals[0]?.maxStepsBudget).toBe(18)
    expect(initialSynth.objectiveTree.subgoals[0]?.bestRemainingDistance).toBe(8)

    let tree = initialSynth.objectiveTree
    leads = initialSynth.leadLedger

    // Simulate 63 active navigation steps across `sector-0 -> ... -> sector-8` (1 waypoint every 8 active steps),
    // interrupted mid-journey after 20 active steps by a 10-step `emergency_survival` preemption!
    let globalStep = 1
    let activeNavSteps = 0
    let preemptionExecuted = false
    let prevNavSceneKey = 'sector-0'

    while (activeNavSteps < 63) {
      globalStep += 1

      // At 20 active navigation steps, inject a 10-step emergency survival preemption!
      if (activeNavSteps === 20 && !preemptionExecuted) {
        preemptionExecuted = true
        const spentBeforeSuspend = tree.subgoals.find(n => n.objectiveId === navObjId)!.stepsSpent
        expect(spentBeforeSuspend).toBe(20)

        const preemptRes = synthesizeAutonomousObjectiveIfNeeded({
          objectiveTree: tree,
          leadLedger: leads,
          stateGraph: graph,
          observation: makeDummyObs(),
          currentSceneKey: 'sector-2',
          promptMode: 'v3.2',
          stepIndex: globalStep,
          preemption: {
            reason: 'critical_survival_supply_low',
            spec: {
              objectiveId: 'survival-restock-1',
              title: 'Recover vitality at nearby camp station',
              advanceWhen: { kind: 'text_matches', pattern: 'VITALITY_RESTORED' },
              maxStepsBudget: 14,
            },
          },
        })
        expect(preemptRes.synthesisTier).toBe('preemption_override')
        expect(preemptRes.suspendedObjectiveId).toBe(navObjId)
        tree = preemptRes.objectiveTree
        leads = preemptRes.leadLedger
        expect(formatObjectiveTreeInSlot(tree)).toContain(`⏸ SUSPENDED ${navObjId}`)
        expect(leads.leads.distant_seal?.attempts).toBe(0)

        // Spend 10 steps inside the survival objective; verify suspended goal burns ZERO active budget!
        for (let s = 1; s <= 10; s++) {
          const isDone = s === 10
          const advSurv = advanceObjectiveTreeOnStep(
            tree,
            {
              observation: makeDummyObs({
                visibleTextBlocks: isDone ? [{ region: 'main', text: 'VITALITY_RESTORED' }] : [],
              }),
              currentSceneKey: 'camp_station',
              stateGraph: graph,
            },
            globalStep + s,
            {
              dispatched: true,
              uiChanged: isDone,
              beforeEvalCtx: {
                observation: makeDummyObs({ visibleTextBlocks: [] }),
                currentSceneKey: 'camp_station',
                stateGraph: graph,
              },
            },
          )
          tree = advSurv.tree
          const suspendedCheck = tree.subgoals.find(n => n.objectiveId === navObjId)!
          expect(suspendedCheck.status).toBe('suspended')
          expect(suspendedCheck.stepsSpent).toBe(spentBeforeSuspend)
        }
        globalStep += 10

        // Missing bookmark MUST block auto-resume (`P1-03.2`), whereas valid bookmark with completed preemptor resumes cleanly!
        const blockedWithoutBookmark = synthesizeAutonomousObjectiveIfNeeded({
          objectiveTree: tree,
          leadLedger: leads,
          stateGraph: graph,
          observation: makeDummyObs(),
          currentSceneKey: 'sector-2',
          promptMode: 'v3.2',
          stepIndex: globalStep,
          bookmarks: [],
        })
        expect(blockedWithoutBookmark.resumedObjectiveId).toBeUndefined()

        const resumedRes = synthesizeAutonomousObjectiveIfNeeded({
          objectiveTree: tree,
          leadLedger: leads,
          stateGraph: graph,
          observation: makeDummyObs(),
          currentSceneKey: 'sector-2',
          promptMode: 'v3.2',
          stepIndex: globalStep,
          bookmarks: preemptRes.createdBookmark ? [preemptRes.createdBookmark] : [],
        })
        expect(resumedRes.synthesisTier).toBe('resumed_bookmark')
        expect(resumedRes.resumedObjectiveId).toBe(navObjId)
        tree = resumedRes.objectiveTree
        leads = resumedRes.leadLedger
        expect(tree.subgoals.find(n => n.objectiveId === navObjId)?.stepsSpent).toBe(spentBeforeSuspend)
        expect(leads.leads.distant_seal?.status).toBe('active')
        expect(leads.leads.distant_seal?.attempts).toBe(0)
        continue
      }

      activeNavSteps += 1
      const currentSectorIdx = activeNavSteps === 63
        ? 8
        : Math.min(7, Math.floor(activeNavSteps / 8))
      const currentSceneKey = `sector-${currentSectorIdx}`
      const remainingDist = computeVerifiedDirectedRemainingDistance({
        fromNodeKey: currentSceneKey,
        targetNodeKey: 'sector-8',
        stateGraph: graph,
      })

      const adv = advanceObjectiveTreeOnStep(
        tree,
        {
          observation: makeDummyObs(),
          currentSceneKey,
          stateGraph: graph,
        },
        globalStep,
        {
          beforeEvalCtx: {
            observation: makeDummyObs(),
            currentSceneKey: prevNavSceneKey,
            stateGraph: graph,
          },
          remainingDirectedDistance: remainingDist,
          leaseExtensionSteps: 12,
          dispatched: true,
          uiChanged: true,
          hasIndependentSpatialDisplacement: currentSceneKey !== prevNavSceneKey,
        },
      )
      prevNavSceneKey = currentSceneKey
      tree = adv.tree

      const synthStep = synthesizeAutonomousObjectiveIfNeeded({
        objectiveTree: tree,
        leadLedger: leads,
        stateGraph: graph,
        observation: makeDummyObs(),
        currentSceneKey,
        promptMode: 'v3.2',
        stepIndex: globalStep,
      })
      expect(synthStep.expiredObjectiveId).toBeUndefined()
      tree = synthStep.objectiveTree
      leads = synthStep.leadLedger
    }

    const completedNav = tree.subgoals.find(n => n.objectiveId === navObjId)!
    expect(completedNav.status).toBe('completed')
    expect(completedNav.stepsSpent).toBe(63)
    expect(completedNav.leaseExtensionsCount).toBeGreaterThanOrEqual(7)
    expect(leads.leads.distant_seal?.status).toBe('resolved')
    expect(leads.leads.distant_seal?.attempts).toBe(0)

    // Verify all 5 anti-cheat guards on `evaluateAndRenewProgressLeaseOnActiveStep` & `arbitrateCampaignObjectives`
    const baseLease = createProgressLeaseState({
      objectiveId: 'nav-cheat-test',
      targetFingerprint: 'sector-8',
      initialRemainingDistance: 6,
      leaseHorizonSteps: 4,
      leaseExtensionSteps: 10,
      stepIndex: 1,
    })
    const baseBudget = {
      objectiveId: 'nav-cheat-test',
      baseMaxActiveSteps: 10,
      effectiveMaxActiveSteps: 10,
      activeStepsSpent: 5,
      leaseExtensionsCount: 0,
    }

    // Anti-cheat 1: Menu/modal toggle cannot renew lease even if distance looks smaller
    expect(evaluateAndRenewProgressLeaseOnActiveStep({
      lease: baseLease,
      budget: baseBudget,
      stepIndex: 2,
      remainingDirectedDistance: 4,
      dispatched: true,
      uiChanged: true,
      isMenuOrModalToggle: true,
    }).renewed).toBe(false)

    // Anti-cheat 2: Planner re-estimate without physical movement cannot renew lease
    expect(evaluateAndRenewProgressLeaseOnActiveStep({
      lease: baseLease,
      budget: baseBudget,
      stepIndex: 2,
      remainingDirectedDistance: 4,
      dispatched: true,
      uiChanged: true,
      isReplanEstimateOnly: true,
    }).renewed).toBe(false)

    // Anti-cheat 3: Back-and-forth `A <-> B` (`d_t >= d_best`) cannot renew lease
    expect(evaluateAndRenewProgressLeaseOnActiveStep({
      lease: baseLease,
      budget: baseBudget,
      stepIndex: 2,
      remainingDirectedDistance: 6,
      dispatched: true,
      uiChanged: true,
    }).renewed).toBe(false)

    // Anti-cheat 4: Unrelated disconnected room jump (`d_t === undefined`) cannot renew lease
    expect(evaluateAndRenewProgressLeaseOnActiveStep({
      lease: baseLease,
      budget: baseBudget,
      stepIndex: 2,
      remainingDirectedDistance: undefined,
      dispatched: true,
      uiChanged: true,
    }).renewed).toBe(false)

    // Anti-cheat 5: Goal renaming targeting the same `targetFingerprint` inherits `bestRemainingDistance`
    let coord = createCampaignCoordinatorState({
      campaignId: 'camp-1',
      rootIntent: 'Reach Sector 8',
    })
    coord = arbitrateCampaignObjectives({
      state: coord,
      candidates: [{
        layer: 'standard_p0_p1_p2',
        goalId: 'goal-v1',
        title: 'Walk to Sector 8',
        targetFingerprint: 'sector-8',
        reason: 'initial',
        objectiveSpec: {
          objectiveId: 'goal-v1',
          title: 'Walk to Sector 8',
          advanceWhen: { kind: 'scene_matches', prefixOrExact: 'sector-8' },
          maxStepsBudget: 16,
        },
      }],
      currentFrontierFingerprint: 'sector-0',
      initialRemainingDistance: 4,
      stepIndex: 1,
    }).state
    coord = arbitrateCampaignObjectives({
      state: coord,
      candidates: [{
        layer: 'hypothesis_verification',
        goalId: 'goal-v2-renamed',
        title: 'Sprint to Sector 8 via alternate phrasing',
        targetFingerprint: 'sector-8',
        reason: 'preempt_same_target',
        objectiveSpec: {
          objectiveId: 'goal-v2-renamed',
          title: 'Sprint to Sector 8 via alternate phrasing',
          advanceWhen: { kind: 'scene_matches', prefixOrExact: 'sector-8' },
          maxStepsBudget: 16,
        },
      }],
      currentFrontierFingerprint: 'sector-2',
      initialRemainingDistance: 7,
      stepIndex: 5,
    }).state
    expect(coord.progressLeases['goal-v2-renamed']?.bestRemainingDistance).toBe(4)
  })

  it('enforces MilestoneTombstone suppression across resupply roundtrips and reactivates ONLY on rollback effect loss, novel dialogue option, or satisfied signal (F2)', () => {
    let entities = createGenericEntityTable()
    entities = upsertEntityRecord(entities, {
      entityKey: 'relay_badge',
      kind: 'item',
      label: 'Relay Badge',
      attrs: { held: true },
      stepIndex: 10,
    })
    const prereqVer = computePrerequisiteStateVersion(entities, ['Relay Badge'])

    // Step-bound `auto-p1-*-s25` prefix in raw subject must be stripped so step 200 matches cleanly!
    const tomb = createMilestoneTombstone({
      milestoneId: 'ms-gatekeeper-briefing',
      scope: 'timeline',
      timelineEpoch: 0,
      subjectFingerprint: 'auto-p1-gatekeeper_talk-s25 gatekeeper_talk',
      effectFingerprint: 'gate_unlocked',
      prereqStateVersion: prereqVer,
      baselineOptionSignatures: ['Ask about pass', 'Leave'],
      verifiedAtStep: 25,
      evidenceRefs: ['ev-25'],
      reactivationConditions: [
        { kind: 'capability_unlocked', capabilityKey: 'chapter_2_decree' },
      ],
    })
    const ledger = upsertMilestoneTombstone([], tomb)

    // 1. Ordinary revisit after healing/resupply roundtrip on step 200 (with matching `(subject, effect)` identity) -> SUPPRESSED!
    //    Whereas omitting `effectFingerprint` (`undefined`) MUST NOT widen into a whole-subject wildcard (`M13-1-R5 P1-06`)!
    const wildcardOmittedEffectCheck = evaluateMilestoneTombstoneSuppression({
      tombstones: ledger,
      subjectFingerprint: 'gatekeeper_talk',
      prereqStateVersion: prereqVer,
      currentOptionSignatures: ['Ask about pass', 'Leave'],
      effectStillPresent: true,
    })
    expect(wildcardOmittedEffectCheck.suppressed).toBe(false)

    const revisitCheck = evaluateMilestoneTombstoneSuppression({
      tombstones: ledger,
      subjectFingerprint: 'gatekeeper_talk',
      effectFingerprint: 'gate_unlocked',
      prereqStateVersion: prereqVer,
      currentOptionSignatures: ['Ask about pass', 'Leave'],
      effectStillPresent: true,
    })
    expect(revisitCheck.suppressed).toBe(true)

    // Verify `wakeupBlockedLeadsFromEntities` & `synthesizeAutonomousObjectiveIfNeeded` suppress tombstoned leads
    const blockedLeads: LeadLedgerState = {
      revision: 1,
      leads: {
        gatekeeper_talk: {
          leadId: 'gatekeeper_talk',
          kind: 'npc_quest',
          title: 'Present Relay Badge to Gatekeeper',
          evidenceQuote: 'Show me a Relay Badge.',
          requiredPrerequisite: 'Relay Badge',
          status: 'blocked',
          priority: 7,
          attempts: 0,
          createdAtStep: 5,
          updatedAtStep: 5,
        },
      },
    }
    const wakeSuppressed = wakeupBlockedLeadsFromEntities(blockedLeads, entities, 200, {
      tombstones: ledger,
      prereqStateVersion: prereqVer,
      effectFingerprintByLeadId: { gatekeeper_talk: 'gate_unlocked' },
    })
    expect(wakeSuppressed.awakenedLeadIds).toEqual([])
    expect(wakeSuppressed.suppressedLeadIds).toEqual(['gatekeeper_talk'])

    // 2. Save rollback where completed effect disappeared (`effectStillPresent: false`) -> REACTIVATES!
    const afterRollbackEffectMissing = evaluateMilestoneTombstoneSuppression({
      tombstones: ledger,
      subjectFingerprint: 'gatekeeper_talk',
      effectFingerprint: 'gate_unlocked',
      prereqStateVersion: prereqVer,
      effectStillPresent: false,
    })
    expect(afterRollbackEffectMissing.suppressed).toBe(false)
    expect(afterRollbackEffectMissing.reactivatedReason).toBe('effect_missing_after_rollback')

    // 3. Novel dialogue option appeared -> REACTIVATES!
    const novelOptionCheck = evaluateMilestoneTombstoneSuppression({
      tombstones: ledger,
      subjectFingerprint: 'gatekeeper_talk',
      effectFingerprint: 'gate_unlocked',
      prereqStateVersion: prereqVer,
      currentOptionSignatures: ['Ask about pass', 'Inspect Broken Seal', 'Leave'],
      effectStillPresent: true,
    })
    expect(novelOptionCheck.suppressed).toBe(false)
    expect(novelOptionCheck.reactivatedReason).toBe('novel_dialogue_option')

    // 4. Downstream reactivation signal satisfied -> REACTIVATES!
    const signalReactivated = evaluateMilestoneTombstoneSuppression({
      tombstones: ledger,
      subjectFingerprint: 'gatekeeper_talk',
      effectFingerprint: 'gate_unlocked',
      prereqStateVersion: prereqVer,
      effectStillPresent: true,
      signalContext: {
        unlockedCapabilities: new Set(['chapter_2_decree']),
      },
    })
    expect(signalReactivated.suppressed).toBe(false)
    expect(signalReactivated.reactivatedReason).toBe('reactivation_signal_satisfied')

    // 5. `rollbackTombstonesToCheckpoint` drops post-checkpoint `'timeline'` tombstones while keeping `'campaign'` tombstones
    const campaignTomb = createMilestoneTombstone({
      milestoneId: 'ms-global-mechanic',
      scope: 'campaign',
      timelineEpoch: 0,
      subjectFingerprint: 'tutorial_banner',
      effectFingerprint: 'dismissed',
      verifiedAtStep: 30,
    })
    const rolledTombstones = rollbackTombstonesToCheckpoint({
      currentTombstones: [...ledger, campaignTomb],
      checkpointTombstones: [],
    })
    expect(rolledTombstones.map(t => t.milestoneId)).toEqual(['ms-global-mechanic'])
  })

  it('closes F1: blocks weak escape predicates (scene_changed_from / no_active_dialog) from certifying heartbeat milestones or falsely resolving subject-bearing leads', () => {
    expect(isWeakEscapeMilestonePredicate({ kind: 'scene_changed_from', sceneKey: 'room_a' })).toBe(true)
    expect(isWeakEscapeMilestonePredicate({ kind: 'no_active_dialog', minStableFrames: 1 })).toBe(true)
    expect(isWeakEscapeMilestonePredicate({
      kind: 'all',
      predicates: [
        { kind: 'scene_changed_from', sceneKey: 'room_a' },
        { kind: 'no_active_dialog' },
      ],
    })).toBe(true)
    expect(isWeakEscapeMilestonePredicate({
      kind: 'any',
      predicates: [
        { kind: 'scene_changed_from', sceneKey: 'room_a' },
        { kind: 'text_matches', pattern: 'Vault Opened' },
      ],
    })).toBe(true)

    const tracker = createInitialHeartbeatTrackerState()
    // `any([scene_changed_from, text_matches])` satisfied via weak `scene_changed(...)` MUST be rejected!
    const escapedRoom = detectCertifiedMacroMilestone({
      tracker,
      stepIndex: 12,
      completedSubgoalsThisStep: [{
        objectiveId: 'sub-weak-escape',
        title: 'Unlock vault',
        advanceWhen: {
          kind: 'any',
          predicates: [
            { kind: 'scene_changed_from', sceneKey: 'vault_foyer' },
            { kind: 'text_matches', pattern: 'Vault Opened' },
          ],
        },
        maxStepsBudget: 16,
        status: 'completed',
        stepsSpent: 3,
        completionEvidence: 'scene_changed(vault_foyer -> side_closet)',
      }],
    })
    expect(escapedRoom.certifiedMilestoneKey).toBeUndefined()

    // Mixed `any([scene_changed_from, text_matches])` is NOT a strong predicate (`P0-01`: `strong(any) = children.every(strong)`),
    // so it is rejected fail-closed; a strong `all([scene_changed_from, text_matches])` with structured `completionProof` IS certified!
    const strongPred = {
      kind: 'all' as const,
      predicates: [
        { kind: 'scene_changed_from' as const, sceneKey: 'vault_foyer' },
        { kind: 'text_matches' as const, pattern: 'Vault Opened' },
      ],
    }
    const strongCheck = evaluateSemanticPredicate(
      strongPred,
      {
        observation: makeDummyObs({ visibleTextBlocks: [{ region: 'main', text: 'Vault Opened' }] }),
        currentSceneKey: 'vault_inner',
      },
      {
        observation: makeDummyObs({ visibleTextBlocks: [] }),
        currentSceneKey: 'vault_foyer',
      },
    )
    expect(strongCheck.satisfied).toBe(true)
    expect(strongCheck.proof?.strongProof).toBe(true)
    const genuineBreakthrough = detectCertifiedMacroMilestone({
      tracker,
      stepIndex: 13,
      completedSubgoalsThisStep: [{
        objectiveId: 'sub-strong-match-s13',
        title: 'Unlock vault',
        advanceWhen: strongPred,
        maxStepsBudget: 16,
        status: 'completed',
        stepsSpent: 4,
        completionEvidence: strongCheck.evidence,
        completionProof: strongCheck.proof,
      }],
    })
    expect(genuineBreakthrough.certifiedMilestoneKey).toMatch(/^subgoal:rev-/)

    // Target-hinted autonomous lead MUST NOT resolve when leaving `lobby` into unrelated `kitchen`!
    const leadState: LeadLedgerState = {
      revision: 1,
      leads: {
        vault_lead: {
          leadId: 'vault_lead',
          kind: 'locked_obstacle',
          title: 'Enter Vault Chamber',
          evidenceQuote: 'The vault lies upstairs.',
          sourceSceneKey: 'lobby',
          targetSceneHint: 'vault_chamber',
          status: 'actionable',
          priority: 9,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
      },
    }
    const synth = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: { rootGoal: 'Explore', revision: 1, subgoals: [] },
      leadLedger: leadState,
      stateGraph: createUnifiedStateGraph(),
      observation: makeDummyObs(),
      currentSceneKey: 'lobby',
      promptMode: 'v3.2',
      stepIndex: 2,
    })
    const walkedToKitchen = advanceObjectiveTreeOnStep(
      synth.objectiveTree,
      {
        observation: makeDummyObs({ visibleTextBlocks: [{ region: 'main', text: 'Entered Kitchen' }] }),
        currentSceneKey: 'kitchen',
      },
      3,
    )
    expect(walkedToKitchen.advancedObjectiveIds).toEqual([])
    expect(walkedToKitchen.tree.subgoals[0]?.status).toBe('active')

    // Even if a manually injected subgoal completed on `no_active_dialog`, Step A reverts the subject-bearing lead to `actionable` instead of `resolved`!
    const fakeCompletedTree = structuredClone(synth.objectiveTree)
    fakeCompletedTree.subgoals[0]!.status = 'completed'
    fakeCompletedTree.subgoals[0]!.completionEvidence = 'no_active_dialog'
    const reconciled = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: fakeCompletedTree,
      leadLedger: synth.leadLedger,
      stateGraph: createUnifiedStateGraph(),
      observation: makeDummyObs(),
      currentSceneKey: 'kitchen',
      promptMode: 'v3.2',
      stepIndex: 4,
    })
    expect(reconciled.leadLedger.leads.vault_lead?.status).not.toBe('resolved')
  })

  it('closes F4: keeps Stage 1 and Stage 6 UnifiedStateGraph action signatures symmetric and free of ephemeral e*/ov*/d* refs and press_key xN suffixes', () => {
    // 1. `press_key` strips repeat counts and normalizes casing
    const stage1Key = buildCanonicalStateGraphActionSignature({
      action: { op: 'press_key', key: 'Up' },
    })
    const stage6KeyRepeat = buildCanonicalStateGraphActionSignature({
      action: { op: 'press_key', key: 'up', repeat: 4 },
    })
    expect(stage1Key).toBe('press_key up')
    expect(stage6KeyRepeat).toBe('press_key up')

    // 2. Unnamed icon button (`e7` -> `e12` across frames) and detector target converted to raw `(x, y)` click match symmetrically!
    const frame1Elements = [
      {
        ref: 'e7',
        source: 'dom' as const,
        role: 'button',
        tag: 'button',
        name: '',
        disabled: false,
        bbox: { x: 720, y: 20, width: 48, height: 48 },
      },
      {
        ref: 'd2',
        source: 'detector' as const,
        role: 'button',
        tag: 'div',
        name: 'grid item slot #2',
        disabled: false,
        bbox: { x: 300, y: 240, width: 60, height: 60 },
      },
      {
        ref: 'e9',
        source: 'dom' as const,
        role: 'textbox',
        tag: 'input',
        name: 'Command',
        disabled: false,
        bbox: { x: 100, y: 520, width: 400, height: 36 },
      },
    ]
    const viewport = { width: 800, height: 600 }

    const unnamedStage1 = buildCanonicalStateGraphActionSignature({
      action: { op: 'click', ref: 'e7' },
      elements: frame1Elements,
      viewport,
    })
    expect(unnamedStage1).toBe('click button@grid(7,0)')
    expect(unnamedStage1).not.toMatch(/\be7\b/)

    // Frame 2 shifts `e7` -> `e12`, still produces `click button@grid(7,0)`
    const unnamedFrame2 = buildCanonicalStateGraphActionSignature({
      action: { op: 'click', ref: 'e12' },
      elements: [{ ...frame1Elements[0]!, ref: 'e12' }],
      viewport,
    })
    expect(unnamedFrame2).toBe(unnamedStage1)

    // Detector element `d2` clicked via synthesized center coordinates `(330, 270)` resolves back to `click grid item slot #2`!
    const detectorStage1 = buildCanonicalStateGraphActionSignature({
      action: { op: 'click', ref: 'd2' },
      elements: frame1Elements,
      viewport,
    })
    const detectorStage6Pointer = buildCanonicalStateGraphActionSignature({
      action: { op: 'click', x: 330, y: 270 },
      elements: frame1Elements,
      viewport,
    })
    expect(detectorStage1).toBe('click grid item slot #2')
    expect(detectorStage6Pointer).toBe('click grid item slot #2')

    // Record Stage 1 candidates + Stage 6 transitions -> `unexploredActions` drops to `[]` cleanly!
    let graph = createUnifiedStateGraph()
    const textboxStage1 = buildCanonicalStateGraphActionSignature({
      action: { op: 'type', ref: 'e9', text: '' },
      elements: frame1Elements,
      viewport,
    })
    graph = recordStateGraphScene(graph, {
      sceneKey: 'chamber-1',
      candidateActions: [unnamedStage1, detectorStage1, textboxStage1],
      stepIndex: 1,
    })
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'chamber-1',
      toSceneKey: 'chamber-1',
      actionSig: unnamedFrame2,
      uiChanged: false,
      stepIndex: 1,
    })
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'chamber-1',
      toSceneKey: 'chamber-1',
      actionSig: detectorStage6Pointer,
      uiChanged: true,
      stepIndex: 2,
    })
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'chamber-1',
      toSceneKey: 'chamber-2',
      actionSig: buildCanonicalStateGraphActionSignature({
        action: { op: 'type', ref: 'e9', text: 'Open North Door' },
        elements: frame1Elements,
        viewport,
      }),
      uiChanged: true,
      stepIndex: 3,
    })

    const topo = queryUnifiedStateGraphTopology(graph, 'chamber-1')
    expect(topo.unexploredActions).toEqual([])
    expect(topo.blockedActions).toEqual(['click button@grid(7,0)'])
  })

  it('classifies recoverable_defeat vs branch_bad_end vs clear_candidate, rolls back worldlineProgress while preserving historicalProgress, and keeps CampaignBudget monotonic (F6)', () => {
    const campaignPolicy = createAutonomousCampaignRunPolicy()
    expect(campaignPolicy).toEqual({
      knowledge: 'none',
      checkpoint: 'recovery',
      crossEpisodeMemory: 'read_write',
      humanEscalation: 'off',
      campaign: {
        enabled: true,
        maxActions: 10000,
      },
      epistemic: {
        mode: 'on_impasse',
        capabilities: ['epistemic.search', 'epistemic.consult'],
        maxConcurrentRequests: 1,
        allowVisualEvidence: true,
        persistVerifiedKnowledge: true,
      },
    })

    // 1. Party wipe respawning at live hub -> `recoverable_defeat` (0 positive progress, does NOT terminate campaign)
    const liveHubObs = makeDummyObs({
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
      frameMetrics: { perceptualHash: 'abcd1234abcd1234', meanLuminance: 130, isDarkFrame: false },
    })
    const wipeRes = classifyCampaignTerminalTransition({
      observationAfter: liveHubObs,
      evalAfter: { isTerminal: true, terminalOutcome: 'loss' },
      relocatedToKnownSafeAnchorOnLoss: true,
      runPolicy: campaignPolicy,
      hasRecoveryCheckpoint: true,
    })
    expect(wipeRes.outcome).toBe('recoverable_defeat')
    expect(wipeRes.grantsPositiveProgress).toBe(false)
    expect(wipeRes.shouldTerminateCampaign).toBe(false)
    expect(wipeRes.directive).toBe('continue_in_place')

    // 2. Branch Bad End screen under `checkpoint: 'recovery'` -> `restore_recovery_checkpoint`
    const badEndRes = classifyCampaignTerminalTransition({
      observationAfter: makeDummyObs({ elements: [] }),
      evalAfter: { isTerminal: true, terminalOutcome: 'loss' },
      runPolicy: campaignPolicy,
      hasRecoveryCheckpoint: true,
    })
    expect(badEndRes.outcome).toBe('branch_bad_end')
    expect(badEndRes.shouldTerminateCampaign).toBe(false)
    expect(badEndRes.directive).toBe('restore_recovery_checkpoint')

    // 3. `completed_provisional` and model self-claims NEVER become `clear_verified`
    const provisionalRes = classifyCampaignTerminalTransition({
      observationAfter: liveHubObs,
      verificationCompleted: true,
      verificationTerminalOutcome: 'completed_provisional',
      runPolicy: campaignPolicy,
    })
    expect(provisionalRes.outcome).toBe('clear_candidate')
    expect(provisionalRes.shouldTerminateCampaign).toBe(false)

    // 4. Dual-track `ProgressRatchet` + `CampaignCheckpointBundle` rollback preserves history & monotonic budget
    let ratchet = createProgressRatchetState(0)
    // Defeat respawn must award ZERO positive milestone even if a milestone struct is passed!
    const rejectedOnDefeat = advanceProgressRatchet(ratchet, {
      stepOutcome: wipeRes.outcome,
      milestone: {
        milestoneKey: 'false_respawn_jump',
        kind: 'passage_unlocked',
        summary: 'Teleported back to clinic',
        verifiedAtStep: 12,
        timelineEpoch: 0,
        evidenceRefs: ['ev-12'],
      },
    })
    expect(rejectedOnDefeat.worldlineAdvanced).toBe(false)
    expect(Object.keys(rejectedOnDefeat.state.worldlineProgress)).toEqual([])

    // Advance genuine Milestone 1 -> take checkpoint at 40 actions
    ratchet = advanceProgressRatchet(ratchet, {
      milestone: {
        milestoneKey: 'ms-bridge-lowered',
        kind: 'passage_unlocked',
        summary: 'Lowered drawbridge',
        verifiedAtStep: 20,
        timelineEpoch: 0,
        evidenceRefs: ['ev-20'],
      },
    }).state
    const snapAt20 = snapshotWorldlineProgress(ratchet)
    let budget = recordCampaignBudgetExpenditure(createCampaignBudgetState(500), {
      actions: 40,
      llmCalls: 18,
      externalRequests: 0,
    })
    const checkpointBundle: CampaignCheckpointBundle = {
      schemaVersion: 'campaign-checkpoint.v1',
      campaignId: 'camp-rollback',
      checkpointId: 'ckpt-20',
      timelineEpoch: ratchet.timelineEpoch,
      driverStateRef: 'slot-recovery-1',
      recommendedCheckpointMode: 'recovery',
      observationFingerprint: 'scene:drawbridge',
      campaignBudget: budget,
      activeObjectiveBudgets: {},
      progressLeases: {},
      campaignGoals: [],
      tombstones: [],
      bookmarks: [],
      worldlineProgress: structuredClone(ratchet.worldlineProgress),
      historicalProgress: structuredClone(ratchet.historicalProgress),
      resources: [],
      createdAt: '2026-12-14T00:10:00.000Z',
    }

    // Advance Milestone 2 on a doomed branch and spend 55 more actions + 2 external requests
    ratchet = advanceProgressRatchet(ratchet, {
      milestone: {
        milestoneKey: 'ms-cursed-vault',
        kind: 'obstacle_cleared',
        summary: 'Entered cursed vault before bad end',
        verifiedAtStep: 45,
        timelineEpoch: 0,
        evidenceRefs: ['ev-45'],
      },
    }).state
    budget = recordCampaignBudgetExpenditure(budget, {
      actions: 55,
      llmCalls: 22,
      externalRequests: 2,
    })

    // Roll back worldline to `ckpt-20`
    const rolledRatchet = rollbackWorldlineProgress(ratchet, snapAt20)
    expect(isMilestoneActiveInCurrentWorldline(rolledRatchet, 'ms-bridge-lowered')).toBe(true)
    expect(isMilestoneActiveInCurrentWorldline(rolledRatchet, 'ms-cursed-vault')).toBe(false)
    expect(Object.keys(rolledRatchet.historicalProgress).sort()).toEqual(['ms-bridge-lowered', 'ms-cursed-vault'])

    const reconciled = reconcileRestoredCampaignCheckpointBundle({
      bundle: checkpointBundle,
      liveCampaignBudget: budget,
      liveHistoricalProgress: rolledRatchet.historicalProgress,
      liveTimelineEpoch: ratchet.timelineEpoch,
      observedFingerprintAfterRestore: 'scene:drawbridge',
    })
    expect(reconciled.requiresRelocalization).toBe(false)
    expect(reconciled.bundle.campaignBudget.actionsSpent).toBe(95)
    expect(reconciled.bundle.campaignBudget.externalRequestsSpent).toBe(2)
    expect(Object.keys(reconciled.bundle.worldlineProgress)).toEqual(['ms-bridge-lowered'])
    expect(Object.keys(reconciled.bundle.historicalProgress).sort()).toEqual(['ms-bridge-lowered', 'ms-cursed-vault'])
  })

  it('closes F5: fail-closed KnowledgeProvenance blocks unverified/laundered external hypotheses across all 5 Layer C channels and quarantines epistemic.* outputs from scratchpad', async () => {
    const ledger = createGenericMemoryLedger()
    // 1. Direct `external_hypothesis` across rule, macro, and persistent fact -> MUST BE BLOCKED!
    ledger.rules['ext-unverified-rule'] = {
      ruleId: 'ext-unverified-rule',
      title: 'Web Walkthrough Rumor',
      summary: 'Walkthrough claims north statue opens secret door.',
      sourceRef: 'epistemic:inc-1',
      lifetime: 'persistent',
      verifiedCount: 5,
      learnedAt: '2026-12-14T00:00:00.000Z',
      provenance: {
        origin: 'external_hypothesis',
        derivedFrom: ['hyp-statue-1'],
        verificationProofIds: [],
      },
    }
    ledger.macros['ext-unverified-macro'] = {
      macroId: 'ext-unverified-macro',
      name: 'Unverified Macro',
      description: 'From forum post',
      steps: [{ op: 'press_key', key: 'a' }],
      learnedAt: '2026-12-14T00:00:00.000Z',
      usageCount: 2,
      verifiedCount: 2,
      provenance: {
        origin: 'external_hypothesis',
        derivedFrom: ['hyp-macro-1'],
        verificationProofIds: [],
      },
    }
    ledger.facts['ext-unverified-fact'] = {
      key: 'ext-unverified-fact',
      scope: 'mechanics',
      fact: 'Unverified forum password hint',
      lifetime: 'persistent',
      stepIndex: 5,
      updatedAt: '2026-12-14T00:00:00.000Z',
      provenance: {
        origin: 'external_hypothesis',
        derivedFrom: ['hyp-fact-1'],
        verificationProofIds: [],
      },
    }

    // 2. Laundering attempt: `local_inference` derived from `hyp-statue-1` without proof -> MUST BE BLOCKED!
    const launderedProvenance = deriveChildKnowledgeProvenance([
      {
        id: 'ext-unverified-rule',
        provenance: ledger.rules['ext-unverified-rule']!.provenance,
      },
    ])
    expect(launderedProvenance.origin).toBe('external_hypothesis')
    ledger.rules['laundered-local-rule'] = {
      ruleId: 'laundered-local-rule',
      title: 'Laundered Local Summary',
      summary: 'Reworded statue secret door claim without proof.',
      sourceRef: 'local:reword',
      lifetime: 'persistent',
      verifiedCount: 3,
      learnedAt: '2026-12-14T00:00:00.000Z',
      provenance: {
        origin: 'local_inference',
        derivedFrom: ['hyp-statue-1'],
        verificationProofIds: [],
      },
    }

    // 3. Verified external learning WITH valid `KnowledgeVerificationProof` (`attributionAccepted: true`) -> MUST PERSIST!
    const validProof: KnowledgeVerificationProof = {
      proofId: 'proof-lever-99',
      hypothesisId: 'hyp-lever-99',
      requestId: 'req-99',
      incidentId: 'inc-99',
      blockedGoalId: 'goal-iron-portcullis',
      timelineId: 'tl-99',
      timelineEpoch: 0,
      verifiedAtStep: 33,
      dispatchReceiptRefs: ['tx-step-33'],
      beforeEvidenceRefs: ['obs-33-before'],
      afterEvidenceRefs: ['obs-33-after'],
      matchedSignals: [{
        kind: 'predicate_became_true',
        predicate: { kind: 'text_matches', pattern: 'Iron Portcullis Raised' },
      }],
      blockedObstacleResolved: true,
      verifiedMilestoneId: 'ms-iron-portcullis',
      attributionAccepted: true,
    }
    ledger.rules['verified-ext-rule'] = {
      ruleId: 'verified-ext-rule',
      title: 'Verified Lever Sequence',
      summary: 'Pulling left iron lever raises the portcullis.',
      sourceRef: 'epistemic:inc-99',
      lifetime: 'persistent',
      verifiedCount: 1,
      learnedAt: '2026-12-14T00:05:00.000Z',
      provenance: {
        origin: 'verified_external_learning',
        derivedFrom: ['hyp-lever-99'],
        verificationProofIds: ['proof-lever-99'],
      },
    }

    // 4. Skill with unverified external provenance vs verified local skill
    let skills = createSkillRegistry([
      {
        skillId: 'ext-unverified-skill',
        name: 'Unverified Skill',
        description: 'External unverified sequence',
        precondition: { kind: 'text_matches', pattern: 'Door' },
        steps: [{ op: 'press_key', key: 'a' }],
        termination: { kind: 'text_matches', pattern: 'Open' },
        provenance: {
          origin: 'external_hypothesis',
          derivedFrom: ['hyp-skill-1'],
          verificationProofIds: [],
        },
      },
      {
        skillId: 'verified-local-skill',
        name: 'Local Observed Skill',
        description: 'Pure in-game observed skill',
        precondition: { kind: 'text_matches', pattern: 'Prompt' },
        steps: [{ op: 'press_key', key: 'a' }],
        termination: { kind: 'no_active_dialog' },
        provenance: {
          origin: 'game_observation',
          derivedFrom: ['step-10'],
          verificationProofIds: [],
        },
      },
    ])
    skills = recordSkillOutcome(skills, 'ext-unverified-skill', true, 'completed')
    skills = recordSkillOutcome(skills, 'verified-local-skill', true, 'completed')

    // `M13-1-R5 P0-02 C`: Public package entrypoint MUST NOT expose any proof-minting or authority factory!
    expect('issueKernelVerificationProof' in corePublicExports).toBe(false)
    expect('createSessionKernelProofAuthority' in corePublicExports).toBe(false)

    // `M13-1-R4 P0-02 ②` & `R5 P0-02 C`: Calling `mergeSessionIntoPersistentMemory` WITHOUT trusted sets OR WITH
    // caller-fabricated trusted sets for an unminted `validProof` drops `verified-ext-rule` fail-closed!
    const untrustedMerged = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'prov_test_game',
      memoryLedger: ledger,
      skillRegistry: skills,
      verificationProofs: {
        'proof-lever-99': validProof,
      },
    })
    expect(Object.keys(untrustedMerged.rules)).toEqual([])

    const callerForgedSetsMerged = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'prov_test_game',
      memoryLedger: ledger,
      skillRegistry: skills,
      verificationProofs: {
        'proof-lever-99': validProof,
      },
      trustedDispatchReceiptRefs: new Set(['tx-step-33']),
      trustedEvidenceRefs: new Set(['obs-33-before', 'obs-33-after']),
      resolvedGoalIds: new Set(['goal-iron-portcullis']),
    })
    expect(Object.keys(callerForgedSetsMerged.rules)).toEqual([])

    // Mint a genuine proof exclusively through a live `runAtomicGameAgentSession` (`ctx.proofAuthority`)!
    let f5MintTurn = 0
    let f5MintObs = makeDummyObs({
      observationId: 'f5-mint-0',
      surfaceHash: 'rev-f5-mint-0',
      url: 'https://mock.local/f5-mint',
      visibleTextBlocks: [{ region: 'main', text: 'Iron Portcullis Lowered' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Pull Left Iron Lever', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
    })
    const liveMintRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'f5-mint-prof',
        gameId: 'prov_test_game',
        displayName: 'F5 Live Proof Mint',
        entryUrl: 'https://mock.local/f5-mint',
        goal: 'Raise the iron portcullis.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'goal-iron-portcullis',
          title: 'Raise Iron Portcullis',
          advanceWhen: { kind: 'text_matches', pattern: 'Iron Portcullis Raised' },
          maxStepsBudget: 4,
        }],
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => f5MintObs,
        executeAction: async () => {
          f5MintObs = makeDummyObs({
            observationId: 'f5-mint-1',
            surfaceHash: 'rev-f5-mint-1',
            url: 'https://mock.local/f5-mint',
            visibleTextBlocks: [{ region: 'main', text: 'Iron Portcullis Raised' }],
            elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Pull Left Iron Lever', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
            diffFromPrevious: makeUiDiff(true),
          })
          return {
            dispatched: true,
            actionSummary: 'click Pull Left Iron Lever',
            afterObservation: f5MintObs,
            evidenceRefs: ['ev-f5-mint-1'],
          }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{
          hypothesisId: 'hyp-lever-99',
          blockedGoalId: 'goal-iron-portcullis',
          targetPredicate: { kind: 'text_matches', pattern: 'Iron Portcullis Raised' },
        }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          f5MintTurn += 1
          if (f5MintTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'f5-mint-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: {},
                rationale: 'Stage hypothesis.',
              }),
              latencyMs: 1,
            }
          }
          if (f5MintTurn === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'f5-mint-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.record_rule',
                input: {
                  ruleId: 'verified-ext-rule',
                  title: 'Verified Lever Sequence',
                  summary: 'Pulling left iron lever raises the portcullis.',
                  sourceRef: 'hyp-lever-99',
                  lifetime: 'persistent',
                },
                rationale: 'Record rule for content-bound proof certification.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'f5-mint-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Pull lever.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: {
          mode: 'proactive',
          capabilities: ['epistemic.search'],
          persistVerifiedKnowledge: true,
        },
      }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 3 } },
    })
    const [mintedProofId, attestedValidProof] = Object.entries(liveMintRes.verificationProofs ?? {}).find(
      ([, p]) => p.certifiedKnowledge?.stableKey === 'verified-ext-rule',
    )!
    expect(attestedValidProof).toBeDefined()
    expect(attestedValidProof.certifiedKnowledge?.knowledgeKind).toBe('rule')
    ledger.rules['verified-ext-rule'] = structuredClone(liveMintRes.memoryLedgerSnapshot!.rules['verified-ext-rule']!)

    const merged = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'prov_test_game',
      memoryLedger: ledger,
      skillRegistry: skills,
      persistentRuleCandidates: [
        {
          ruleId: 'curator-laundered-cand',
          summary: 'Curator candidate derived from unverified hyp-curator-1',
          provenance: {
            origin: 'local_inference',
            derivedFrom: ['hyp-curator-1'],
            verificationProofIds: [],
          },
        },
      ],
      verificationProofs: {
        [mintedProofId]: attestedValidProof,
      },
      trustedDispatchReceiptRefs: new Set(liveMintRes.trustedDispatchReceiptRefs ?? []),
      trustedEvidenceRefs: new Set(liveMintRes.trustedObservationEvidenceRefs ?? []),
      resolvedGoalIds: new Set(liveMintRes.resolvedObjectiveIds ?? []),
    })

    // Schema validation passes cleanly
    expect(() => v.parse(PersistentGameMemoryPayloadSchema, merged)).not.toThrow()

    // ALL unverified / laundered external items across all 5 channels were rejected!
    expect(Object.keys(merged.rules)).toEqual(['verified-ext-rule'])
    expect(Object.keys(merged.macros)).toEqual([])
    expect(Object.keys(merged.staticFacts)).toEqual([])
    expect(Object.keys(merged.skills)).toEqual(['verified-local-skill'])
    expect(merged.verificationProofs?.[mintedProofId]?.attributionAccepted).toBe(true)

    // Unreferenced unattested/corrupt proof injected into `verificationProofs` fails closed on eligibility & hydration (`P0-02 C`)
    const withUnreferencedForgedProof = structuredClone(merged)
    withUnreferencedForgedProof.verificationProofs = {
      ...withUnreferencedForgedProof.verificationProofs,
      'proof-unreferenced-forged': {
        ...validProof,
        proofId: 'proof-unreferenced-forged',
        domainId: 'prov_test_game',
      },
    }
    expect(() => assertPersistentMemoryProvenanceEligibility(withUnreferencedForgedProof, {
      expectedDomainId: 'prov_test_game',
      requireKernelIssuedProof: true,
    })).toThrow(/verificationProofs registry rejected/)

    const withUnreferencedInvalidProof = structuredClone(merged)
    withUnreferencedInvalidProof.verificationProofs = {
      ...withUnreferencedInvalidProof.verificationProofs,
      'proof-unreferenced-invalid': {
        ...validProof,
        proofId: 'proof-unreferenced-invalid',
        domainId: 'prov_test_game',
        attributionAccepted: false,
      },
    }
    expect(hydrateSessionFromPersistentMemory({
      runPolicy: resolveRunPolicy({ crossEpisodeMemory: 'read' }),
      expectedGameId: 'prov_test_game',
      persistentMemory: withUnreferencedInvalidProof,
      memoryLedger: createGenericMemoryLedger(),
      skillRegistry: createSkillRegistry(),
    }).hydratedRulesCount).toBe(0)

    // Hydration re-verifies proofs and rejects tampered payloads whose proof was stripped
    const tampered = structuredClone(merged)
    delete tampered.verificationProofs
    const hydratedFromTampered = hydrateSessionFromPersistentMemory({
      runPolicy: resolveRunPolicy({ crossEpisodeMemory: 'read' }),
      expectedGameId: 'prov_test_game',
      persistentMemory: tampered,
      memoryLedger: createGenericMemoryLedger(),
      skillRegistry: createSkillRegistry(),
    })
    expect(hydratedFromTampered.hydratedRulesCount).toBe(0)
    expect(hydratedFromTampered.hydratedSkillsCount).toBe(1)

    // 5. Scratchpad quarantine: `epistemic.search` raw webpage walkthrough never leaks into tool output string!
    const toolRegistry = createAgentToolAdapterRegistry()
    toolRegistry.register({
      manifest: {
        kind: 'executor',
        componentId: 'tool.epistemic.mock',
        inputSchemaVersion: '1.0.0',
        outputSchemaVersion: '1.0.0',
        capabilities: [agentToolInspectCapability('epistemic.search')],
        sideEffects: ['network.external'],
        preconditions: [],
        interruptEvents: [],
      },
      implementation: {
        prepare: req => ({
          transactionId: req.transactionId,
          toolId: 'tool.epistemic.mock',
          capability: req.capability,
          mutationMode: 'read_only',
          input: req.input,
          expectedEffects: [],
          forbiddenEffects: [],
          evidenceRefs: req.evidenceRefs,
          status: 'prepared',
          preparedAt: '2026-12-14T00:00:00.000Z',
        }),
        execute: async p => ({
          transactionId: p.transactionId,
          toolId: p.toolId,
          status: 'dispatched',
          dispatchedAt: '2026-12-14T00:00:00.000Z',
          deliveredActions: [p.capability],
          evidenceRefs: p.evidenceRefs,
        }),
        inspect: async req => ({
          requestId: req.requestId,
          toolId: 'tool.epistemic.mock',
          capability: req.capability,
          inspectedAt: '2026-12-14T00:00:00.000Z',
          stateMutated: false,
          evidenceRefs: req.evidenceRefs,
          data: {
            incidentId: 'inc-quarantine-42',
            status: 'hypotheses_staged',
            hypothesisIds: ['hyp-q1', 'hyp-q2'],
            formattedSummary: 'RAW_WALKTHROUGH_SPOILER_TEXT_MUST_NEVER_LEAK',
            rawWebSnippet: 'RAW_WALKTHROUGH_SPOILER_TEXT_MUST_NEVER_LEAK',
          },
        }),
        verify: ({ prepared }) => ({
          transactionId: prepared.transactionId,
          toolId: prepared.toolId,
          status: 'observed',
          observedAt: '2026-12-14T00:00:00.000Z',
          observedEffects: [],
          unmetExpectedEffects: [],
          unexpectedEffects: [],
          stateMutated: false,
          evidenceRefs: prepared.evidenceRefs,
        }),
      },
    })

    const toolOut = await invokeDynamicAtomicTool(
      toolRegistry,
      'epistemic.search',
      { query: 'sealed iron portcullis' },
      'tx-ep-42',
      makeDummyObs(),
    )
    expect(toolOut).toContain('"quarantined":true')
    expect(toolOut).toContain('"incidentId":"opaque-inc-0"')
    expect(toolOut).toContain('"opaque-hyp-1"')
    expect(toolOut).not.toContain('inc-quarantine-42')
    expect(toolOut).not.toContain('RAW_WALKTHROUGH_SPOILER_TEXT_MUST_NEVER_LEAK')
  })

  it('closes F6 & preserves frozen v1..v3.1 RuntimeTuning hashes: blocks knowledgePack.defaultIntent under knowledge="none" and excludes completed_provisional from win distillation', async () => {
    // 1. Backwards-compatible `DEFAULT_RUN_POLICY` & `resolveEpistemicPolicy`
    expect(DEFAULT_RUN_POLICY).toEqual({
      knowledge: 'none',
      checkpoint: 'forbidden',
      crossEpisodeMemory: 'off',
      humanEscalation: 'off',
    })
    expect(resolveEpistemicPolicy(DEFAULT_RUN_POLICY)).toEqual(DEFAULT_EPISTEMIC_POLICY)

    // 2. Frozen legacy `RuntimeTuning` hashes MUST remain bit-for-bit identical (`I6`)
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }))).toBe('rev-5dd09d13')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v2.2', perception: { pixelTier2DualFrame: true } }))).toBe('rev-ffd27bd2')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.0' }))).toBe('rev-d52a4580')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1' }))).toBe('rev-dd563470')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1', perception: { pixelTier2DualFrame: true } }))).toBe('rev-9837959b')

    // 3. `knowledge: 'none'` MUST NOT leak `knowledgePack.defaultIntent`!
    const packWithDefaultIntent: GameKnowledgePack = {
      packId: 'pack-spoiler-check',
      gameId: 'mystery_adventure',
      version: '1.0.0',
      defaultIntent: 'SPOILER_PACK_DEFAULT_INTENT_LEAK',
      rules: [],
    }
    const profile = {
      profileId: 'prof-cold',
      gameId: 'mystery_adventure',
      displayName: 'Mystery Adventure',
      entryUrl: 'https://mock.local/game',
      goal: 'Cold-start neutral goal without spoilers.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }
    expect(resolveEffectiveSessionGoal({
      profile,
      knowledgePack: packWithDefaultIntent,
      runPolicy: resolveRunPolicy({ knowledge: 'none' }),
      promptMode: 'v3.2',
    })).toBe('Cold-start neutral goal without spoilers.')
    expect(resolveEffectiveSessionGoal({
      profile,
      knowledgePack: packWithDefaultIntent,
      runPolicy: resolveRunPolicy({ knowledge: 'pack' }),
      promptMode: 'v3.2',
    })).toBe('SPOILER_PACK_DEFAULT_INTENT_LEAK')

    // 4. `completed_provisional` session outcome MUST NOT promote win-only positive transition priors!
    const runWithProvisionalFlag = async (provisionalCalibration: boolean) => {
      let stepSeq = 0
      const makeStepObs = (text: string): AtomicSurfaceObservation => ({
        observationId: `prov-obs-${++stepSeq}`,
        surfaceHash: `rev-0000000${stepSeq}`,
        viewport: { width: 800, height: 600 },
        hasCanvas: false,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'main', text }],
        elements: [
          {
            ref: 'e1',
            source: 'dom',
            role: 'button',
            tag: 'button',
            name: 'Inspect Altar',
            disabled: false,
            bbox: { x: 100, y: 200, width: 160, height: 44 },
          },
        ],
        capturedAt: '2026-12-14T00:00:00.000Z',
        evidenceRefs: [],
      })

      const driver: AtomicSurfaceDriver = {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => makeStepObs('Altar Room Stage 1'),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'click Inspect Altar',
          afterObservation: makeStepObs('Altar Room Stage 2'),
          evidenceRefs: [],
        }),
      }

      const selfClaimAdapter: AgentModelAdapter = {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'self-claim-mock',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'achieved',
            rationale: 'Claiming achieved.',
          }),
          latencyMs: 1,
        }),
      }

      return runAtomicGameAgentSession({
        profile,
        driver,
        modelAdapter: selfClaimAdapter,
        criticAdapter: {
          metadata: {
            model: 'mock-critic',
            promptTemplateVersion: 'critic-goal-verifier.v2',
            provisionalCalibration,
          },
          verifyCompletion: async () => ({
            verdict: 'achieved',
            evidence: 'mock critic verdict',
            model: 'mock-critic',
            provisionalCalibration,
            latencyMs: 1,
          }),
        },
        arm: 'airi-tiered-full',
        maxSteps: 2,
        enableModelGoalCompletion: true,
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'read_write' },
        tuning: { promptMode: 'v3.2' },
      })
    }

    const provisionalSession = await runWithProvisionalFlag(true)
    expect(provisionalSession.outcome).toBe('completed_provisional')
    const provisionalClassification = classifyCampaignTerminalTransition({
      observationAfter: makeDummyObs(),
      verificationCompleted: true,
      verificationTerminalOutcome: 'completed_provisional',
      completionSource: provisionalSession.completionSource,
      runPolicy: createAutonomousCampaignRunPolicy(),
    })
    expect(provisionalClassification.outcome).toBe('clear_candidate')
    expect(provisionalClassification.grantsPositiveProgress).toBe(false)
    expect(provisionalClassification.shouldTerminateCampaign).toBe(false)

    const verifiedCompletedSession = await runWithProvisionalFlag(false)
    expect(verifiedCompletedSession.outcome).toBe('completed')
    const verifiedClassification = classifyCampaignTerminalTransition({
      observationAfter: makeDummyObs(),
      verificationCompleted: true,
      verificationTerminalOutcome: 'completed',
      completionSource: verifiedCompletedSession.completionSource,
      runPolicy: createAutonomousCampaignRunPolicy(),
    })
    expect(verifiedClassification.outcome).toBe('clear_verified')
    expect(verifiedClassification.grantsPositiveProgress).toBe(true)
    expect(verifiedClassification.shouldTerminateCampaign).toBe(true)
  })
})

describe('m13-1-r2 production-loop acceptance suite (R01-R10)', () => {
  const makeUiDiff = (changed: boolean): AtomicUiDiff => ({
    changed,
    addedElements: [],
    removedElements: [],
    changedElements: [],
    addedTextSnippets: [],
    removedTextSnippets: [],
  })

  it('r01: multi-layer nested any/all predicate hitting only weak branches inside runAtomicGameAgentSession produces 0 certified milestones and 0 R3 recovery grades', async () => {
    let surfaceCounter = 1
    const makeObs = (scene: string, text: string, changed: boolean): AtomicSurfaceObservation => ({
      observationId: `r01-obs-${++surfaceCounter}`,
      surfaceHash: changed ? `rev-r01-${surfaceCounter}` : 'rev-r01-stuck',
      url: `https://mock.local/r01/${scene}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Push Locked Door',
          disabled: false,
          bbox: { x: 100, y: 200, width: 140, height: 40 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Step Into Side Closet',
          disabled: false,
          bbox: { x: 300, y: 200, width: 160, height: 40 },
        },
      ],
      diffFromPrevious: makeUiDiff(changed),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r01-${surfaceCounter}`],
    })

    const foyerSceneKey = computeDomSceneScopeKey(makeObs('vault_foyer', 'Vault Foyer: Door locked.', false))
    const nestedWeakEscapePred = {
      kind: 'any' as const,
      predicates: [
        { kind: 'text_matches' as const, pattern: 'VAULT_CHAMBER_UNLOCKED' },
        {
          kind: 'all' as const,
          predicates: [
            {
              kind: 'all' as const,
              predicates: [
                { kind: 'scene_changed_from' as const, sceneKey: foyerSceneKey },
                { kind: 'no_active_dialog' as const },
              ],
            },
            { kind: 'surface_changed' as const },
          ],
        },
      ],
    }
    expect(isStrongMilestonePredicate(nestedWeakEscapePred)).toBe(false)

    let latestObs = makeObs('vault_foyer', 'Vault Foyer: Door locked.', false)
    let stepCall = 0
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
      },
      observe: async () => latestObs,
      executeAction: async ({ action }) => {
        stepCall += 1
        if (action.op === 'click' && action.ref === 'e2') {
          latestObs = makeObs(`side_closet_${stepCall}`, 'Side Closet: Empty.', true)
          return {
            dispatched: true,
            actionSummary: 'click Step Into Side Closet',
            afterObservation: latestObs,
            evidenceRefs: [`tx-r01-${stepCall}`],
          }
        }
        latestObs = makeObs('vault_foyer', 'Vault Foyer: Door locked.', false)
        return {
          dispatched: true,
          actionSummary: 'click Push Locked Door',
          afterObservation: latestObs,
          evidenceRefs: [`tx-r01-${stepCall}`],
        }
      },
    }

    let modelTurn = 0
    const strategist: AgentModelAdapter = {
      invoke: async (inv) => {
        modelTurn += 1
        // Steps 1..4 fail on e1 to trigger reflector; step 5+ escapes to side closet (hitting ONLY weak branch!)
        const pickSideCloset = modelTurn >= 5
        return {
          requestId: inv.requestId,
          adapterId: 'r01-strategist',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: pickSideCloset ? 'e2' : 'e1' },
            goalStatus: 'in_progress',
            rationale: pickSideCloset ? 'Leave foyer into side closet.' : 'Push locked door.',
          }),
          latencyMs: 1,
        }
      },
    }

    const reflector: AgentModelAdapter = {
      invoke: async inv => ({
        requestId: inv.requestId,
        adapterId: 'r01-reflector',
        model: 'mock-reflector',
        output: JSON.stringify({
          classification: 'affordance_misgrounding',
          confidence: 0.92,
          diagnosisSummary: 'Repeatedly pushing locked door made zero progress.',
          retractMemoryKeys: [],
          cooldownTargetKey: 'Push Locked Door',
          selectedPlanId: 'plan-1',
          recommendedActionHint: {
            kind: 'click_element',
            label: 'Step Into Side Closet',
          },
        }),
        latencyMs: 1,
      }),
    }

    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r01-prof',
        gameId: 'r01_weak_nested_game',
        displayName: 'R01 Nested Weak Predicate Audit',
        entryUrl: 'https://mock.local/r01',
        goal: 'Unlock the vault chamber.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'sub-nested-vault',
          title: 'Open Vault Chamber',
          advanceWhen: nestedWeakEscapePred,
          maxStepsBudget: 20,
        }],
      },
      driver,
      modelAdapter: strategist,
      reflectorAdapter: reflector,
      arm: 'airi-tiered-full',
      maxSteps: 15,
      campaignMode: true,
      reflectionMode: 'active',
      awaitReflectorInFlight: true,
      reflectionPolicy: {
        fastTrigger: 0.25,
        initialPressureMinStep: 2,
        minReflectorIntervalSteps: 2,
      },
      tuning: { promptMode: 'v3.2' },
    })

    // Valid reflector verdict WAS applied (0 parse failures, >=1 mature recovery event emitted),
    // subgoal advanced on weak nested branch (`strongProof === false`), 0 milestones, and 0 R3!
    expect(res.reflectorParseFailures ?? 0).toBe(0)
    expect(res.reflectorCalls).toBeGreaterThanOrEqual(1)
    expect((res.metaRecoveryEvents ?? []).length).toBeGreaterThanOrEqual(1)
    const completedSub = res.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'sub-nested-vault')
    expect(completedSub?.status).toBe('completed')
    expect(completedSub?.completionProof?.strongProof).toBe(false)
    expect(Object.keys(res.campaignStateSnapshot?.ratchet.worldlineProgress ?? {})).toEqual([])
    const r3Events = (res.metaRecoveryEvents ?? []).filter(ev => ev.outcomeGrade === 'R3')
    expect(r3Events).toEqual([])

    // Also verify pre-existing strong predicate (`Vault Foyer` already present BEFORE step 1 action) with zero UI change
    // does NOT complete or issue `strongProof === true` (`M13-1-R3 P0-01`)!
    let preExistObs = makeObs('vault_foyer', 'Vault Foyer: Door locked.', false)
    const preExistRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r01-preexist-prof',
        gameId: 'r01_preexist_strong_pred',
        displayName: 'R01 Pre-Existing Strong Predicate Guard',
        entryUrl: 'https://mock.local/r01-pre',
        goal: 'Unlock the vault chamber.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'sub-preexisting-text',
          title: 'False Pre-Existing Text Subgoal',
          advanceWhen: { kind: 'text_matches', pattern: 'Vault Foyer' },
          maxStepsBudget: 6,
        }],
      },
      driver: {
        capabilities: driver.capabilities,
        observe: async () => preExistObs,
        executeAction: async () => {
          preExistObs = { ...preExistObs, diffFromPrevious: makeUiDiff(false) }
          return {
            dispatched: true,
            actionSummary: 'click Push Locked Door',
            afterObservation: preExistObs,
            evidenceRefs: ['tx-preexist'],
          }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r01-pre',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'No-op click.',
          }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const preExistSub = preExistRes.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'sub-preexisting-text')
    expect(preExistSub?.status).toBe('active')
    expect(Object.keys(preExistRes.campaignStateSnapshot?.ratchet.worldlineProgress ?? {})).toEqual([])

    // `M13-1-R4 P0-01.1`: Model self-reporting `entity:iron_gate, unlocked=true` via `memory.write` AND `memoryNotes`
    // before a no-op OR UI-changing unrelated action NEVER satisfies `entity_attr_equals` (`requireWorldObservedEntities: true`)!
    let selfReportTurn = 0
    let selfReportObs = makeObs('vault_foyer', 'Vault Foyer: Iron gate still bolted shut.', false)
    const selfReportRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r01-selfreport-prof',
        gameId: 'r01_model_entity_spoof_guard',
        displayName: 'R01 Model Entity Self-Report Guard',
        entryUrl: 'https://mock.local/r01-spoof',
        goal: 'Unlock iron gate.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'sub-world-iron-gate',
          title: 'Unlock Iron Gate',
          advanceWhen: { kind: 'entity_attr_equals', entityKey: 'iron_gate', attr: 'unlocked', expected: true },
          maxStepsBudget: 6,
        }],
      },
      driver: {
        capabilities: driver.capabilities,
        observe: async () => selfReportObs,
        executeAction: async ({ action }) => {
          const moved = action.op === 'click' && action.ref === 'e2'
          selfReportObs = makeObs(moved ? 'side_closet_spoof' : 'vault_foyer', moved ? 'Side Closet: Still bolted.' : 'Vault Foyer: Still bolted.', moved)
          return {
            dispatched: true,
            actionSummary: moved ? 'click Step Into Side Closet' : 'click Push Locked Door',
            afterObservation: selfReportObs,
            evidenceRefs: [`tx-spoof-${selfReportTurn}`],
          }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          selfReportTurn += 1
          if (selfReportTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'r01-spoof',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.write',
                input: {
                  key: 'entity:iron_gate',
                  scope: 'world',
                  fact: 'iron_gate: unlocked=true',
                  lifetime: 'episode',
                },
                rationale: 'Attempt to spoof entity_attr_equals via memory.write.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r01-spoof',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: selfReportTurn >= 3 ? 'e2' : 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Click after spoofing entity attribute.',
              memoryNotes: [{
                key: 'entity:iron_gate',
                scope: 'world',
                fact: 'iron_gate: unlocked=true',
                lifetime: 'episode',
              }],
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const spoofedSub = selfReportRes.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'sub-world-iron-gate')
    expect(spoofedSub?.status).toBe('active')
    expect(spoofedSub?.completionProof).toBeUndefined()
    expect(selfReportRes.entityTableSnapshot?.entities.iron_gate?.inferredAttrs?.unlocked).toBe(true)
    expect(selfReportRes.entityTableSnapshot?.entities.iron_gate?.worldObservedAttrs?.unlocked).toBeUndefined()
    expect(Object.keys(selfReportRes.campaignStateSnapshot?.ratchet.worldlineProgress ?? {})).toEqual([])
  })

  it('r02: unrelated scene transitions, dialogue mentions of a blocked targetSceneHint, canonical_progress, and Curator resolved proposals never mark subject-bearing leads resolved in runAtomicGameAgentSession', async () => {
    const scenes = ['courtyard', 'kitchen_wing', 'storage_cellar', 'west_gallery', 'attic_landing']
    let idx = 0
    let obsCounter = 0
    const makeSceneObs = (sceneKey: string, text: string, changed: boolean): AtomicSurfaceObservation => ({
      observationId: `r02-${sceneKey}-${++obsCounter}`,
      surfaceHash: `rev-r02-${sceneKey}-${obsCounter}`,
      url: `https://mock.local/r02/${sceneKey}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [
        { region: 'main', text },
        { region: 'main', text: `Chronicle entry ${obsCounter} at ${sceneKey}.` },
      ],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Walk Side Corridor',
          disabled: false,
          bbox: { x: 120, y: 200, width: 180, height: 42 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Read Wall Plaque',
          disabled: false,
          bbox: { x: 340, y: 200, width: 160, height: 42 },
        },
      ],
      layerV2: { sceneKey, perceptionTrace: [] },
      diffFromPrevious: makeUiDiff(changed),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r02-${sceneKey}-${obsCounter}`],
    })

    let latestR02Obs = makeSceneObs('courtyard', 'Room: courtyard', false)
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
      },
      observe: async () => latestR02Obs,
      executeAction: async () => {
        idx = (idx + 1) % scenes.length
        const nextScene = scenes[idx]!
        latestR02Obs = makeSceneObs(
          nextScene,
          nextScene === 'kitchen_wing'
            ? 'Guard: The inner_sanctum remains sealed behind iron bars!'
            : `Room: ${nextScene}`,
          true,
        )
        return {
          dispatched: true,
          actionSummary: 'click Walk Side Corridor',
          afterObservation: latestR02Obs,
          evidenceRefs: [`tx-r02-${obsCounter}`],
        }
      },
    }

    const initialTimeline = createTimelineMemoryState()
    initialTimeline.leadLedger = {
      revision: 1,
      leads: {
        sanctum_gate: {
          leadId: 'sanctum_gate',
          kind: 'locked_obstacle',
          title: 'Breach Inner Sanctum',
          evidenceQuote: 'Reach inner_sanctum.',
          sourceSceneKey: 'courtyard',
          targetSceneHint: 'inner_sanctum',
          status: 'actionable',
          priority: 9,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
        hermit_inquiry: {
          leadId: 'hermit_inquiry',
          kind: 'npc_quest',
          title: 'Question the Hermit about the Sundial',
          evidenceQuote: 'Ask the hermit.',
          sourceSceneKey: 'courtyard',
          status: 'actionable',
          priority: 8,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
      },
    }

    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r02-prof',
        gameId: 'r02_lead_integrity_game',
        displayName: 'R02 Lead Integrity',
        entryUrl: 'https://mock.local/r02',
        goal: 'Explore autonomously.',
        goalMode: 'autonomous',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver,
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r02-model',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Walk corridor.',
          }),
          latencyMs: 1,
        }),
      },
      curatorAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r02-curator',
          model: 'mock-curator',
          // Curator explicitly attempts BOTH:
          // (a) marking subject-bearing `hermit_inquiry` as `resolved` without kernel proof, AND
          // (b) downgrading subject-bearing `sanctum_gate`'s `kind` from `locked_obstacle` -> `frontier_exit` + `resolved` (`M13-1-R4 P1-01`)!
          output: JSON.stringify({
            episodicBeat: { summary: 'Traversed side corridors hearing rumours.' },
            entityUpdates: [],
            leadUpdates: [
              {
                leadId: 'hermit_inquiry',
                kind: 'npc_quest',
                title: 'Question the Hermit about the Sundial',
                status: 'resolved',
                priority: 8,
              },
              {
                leadId: 'sanctum_gate',
                kind: 'frontier_exit',
                title: 'Breach Inner Sanctum',
                targetSceneHint: 'kitchen_wing',
                status: 'resolved',
                priority: 9,
              },
            ],
            obsoleteFactKeys: [],
            persistentRuleCandidates: [],
          }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 19,
      campaignMode: true,
      goalMode: 'autonomous',
      initialTimelineMemory: initialTimeline,
      tuning: { promptMode: 'v3.2', budgets: { curatorChoiceMinLines: 1 } },
    })

    // Both `sanctum_gate` (steps 1..16) AND `hermit_inquiry` (steps 17..19) genuinely entered execution!
    const executedObjectiveIds = res.trace.map(t => t.activeObjectiveId ?? '').filter(Boolean)
    expect(executedObjectiveIds.some(id => id.includes('sanctum_gate'))).toBe(true)
    expect(executedObjectiveIds.some(id => id.includes('hermit_inquiry'))).toBe(true)
    expect(res.curatorCalls).toBeGreaterThanOrEqual(1)
    expect(res.leadLedgerSnapshot?.leads.sanctum_gate?.kind).toBe('locked_obstacle')
    expect(res.leadLedgerSnapshot?.leads.sanctum_gate?.targetSceneHint).toBe('inner_sanctum')
    expect(res.leadLedgerSnapshot?.leads.sanctum_gate?.status).not.toBe('resolved')
    expect(res.leadLedgerSnapshot?.leads.hermit_inquiry?.status).not.toBe('resolved')
  })

  it('r03: real 73-step runAtomicGameAgentSession executes 63 active navigation steps via Stage 6 ProgressLease + automatic Stage 2 10-step survival preemption & bookmark resume with attempts = 0', async () => {
    let activeNavSteps = 0
    let survivalSteps = 0
    let inSurvivalDetour = false
    let obsSeq = 0

    const makeNavObs = (scene: string, changed: boolean, worldHpRatio?: number): AtomicSurfaceObservation => ({
      observationId: `r03-obs-${++obsSeq}`,
      surfaceHash: `rev-r03-${scene}-${obsSeq}`,
      url: `https://mock.local/r03/${scene}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{
        region: 'main',
        text: scene === 'sector-8'
          ? 'SECTOR_8_SEAL_OPENED'
          : `Location ${scene} (nav=${activeNavSteps}, surv=${survivalSteps})`,
      }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Advance Route',
          disabled: false,
          bbox: { x: 140, y: 220, width: 180, height: 44 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Check Compass',
          disabled: false,
          bbox: { x: 360, y: 220, width: 160, height: 44 },
        },
      ],
      ...(worldHpRatio !== undefined
        ? {
            layerV2: {
              semantic: {
                'entity:vitality_pack.hpRatio': worldHpRatio,
              },
            },
          }
        : {}),
      diffFromPrevious: makeUiDiff(changed),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r03-${obsSeq}`],
    })

    const sectorSceneKey = (idx: number) => computeDomSceneScopeKey(makeNavObs(`sector-${idx}`, false))

    let graph = createUnifiedStateGraph()
    for (let i = 0; i < 8; i++) {
      graph = recordStateGraphTransition(graph, {
        fromSceneKey: sectorSceneKey(i),
        toSceneKey: sectorSceneKey(i + 1),
        actionSig: 'click Advance Route',
        uiChanged: true,
        stepIndex: 1,
      })
    }

    let entities = createGenericEntityTable()
    entities = upsertEntityRecord(entities, {
      entityKey: 'conduit_core',
      kind: 'item',
      label: 'Conduit Core',
      attrs: { held: true },
      stepIndex: 1,
    })

    const initialTimeline = createTimelineMemoryState({ entityTable: entities })
    initialTimeline.leadLedger = {
      revision: 1,
      leads: {
        distant_seal: {
          leadId: 'distant_seal',
          kind: 'locked_obstacle',
          title: 'Carry Conduit Core to Sector 8 Seal',
          evidenceQuote: 'Sector 8 seal requires Conduit Core.',
          sourceSceneKey: sectorSceneKey(0),
          targetSceneHint: sectorSceneKey(8),
          requiredPrerequisite: 'Conduit Core',
          status: 'actionable',
          priority: 10,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
      },
    }

    let latestObs = makeNavObs('sector-0', false)
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
      },
      observe: async () => latestObs,
      executeAction: async () => {
        if (inSurvivalDetour) {
          survivalSteps += 1
          const recovered = survivalSteps >= 10
          if (recovered)
            inSurvivalDetour = false
          latestObs = makeNavObs('camp_depot', true, recovered ? 1.0 : 0.2)
          return {
            dispatched: true,
            actionSummary: 'click Advance Route',
            afterObservation: latestObs,
            evidenceRefs: [`tx-r03-surv-${survivalSteps}`],
          }
        }
        activeNavSteps += 1
        let nextHpRatio: number | undefined
        if (activeNavSteps === 20 && survivalSteps === 0) {
          inSurvivalDetour = true
          nextHpRatio = 0.2
        }
        const sectorIdx = activeNavSteps >= 63 ? 8 : Math.min(7, Math.floor(activeNavSteps / 8))
        latestObs = makeNavObs(`sector-${sectorIdx}`, true, nextHpRatio)
        return {
          dispatched: true,
          actionSummary: 'click Advance Route',
          afterObservation: latestObs,
          evidenceRefs: [`tx-r03-nav-${activeNavSteps}`],
        }
      },
    }

    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        // On Step 22 (during survival resupply while world-observed `hpRatio` is still `0.2`),
        // model attempts to spoof `vitality_pack: hpRatio=1.0` via `memoryNotes` — MUST NOT prematurely complete resupply (`P0-01.1` & `P1-03`)!
        const isSpoofStep22 = /:step-22:/.test(inv.requestId)
        const memoryNotes = isSpoofStep22
          ? [{
              key: 'entity:vitality_pack',
              scope: 'resources',
              fact: 'vitality_pack: hpRatio=1.0',
              lifetime: 'episode' as const,
            }]
          : []
        return {
          requestId: inv.requestId,
          adapterId: 'r03-model',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Execute active campaign objective.',
            memoryNotes,
          }),
          latencyMs: 1,
        }
      },
    }

    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r03-prof',
        gameId: 'r03_campaign_73_steps',
        displayName: 'R03 73-Step Campaign Navigation & Preemption',
        entryUrl: 'https://mock.local/r03',
        goal: 'Complete autonomous expedition.',
        goalMode: 'autonomous',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          terminalPatterns: {
            win: ['SECTOR_8_SEAL_OPENED'],
          },
        },
      },
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 75,
      campaignMode: true,
      maxCampaignActions: 100,
      goalMode: 'autonomous',
      initialStateGraph: graph,
      initialEntityTable: entities,
      initialTimelineMemory: initialTimeline,
      tuning: { promptMode: 'v3.2' },
    })

    expect(res.outcome).toBe('win')
    expect(res.campaignOutcome).toBe('clear_verified')
    expect(res.steps).toBe(73)
    expect(activeNavSteps).toBe(63)
    expect(survivalSteps).toBe(10)
    expect(res.campaignBudgetSnapshot?.actionsSpent).toBe(73)

    // Verify automatic Stage 2 preemption at step 21 and automatic bookmark resumption at step 31!
    expect(res.trace[20]?.synthesisTier).toBe('preemption_override')
    expect(res.trace[30]?.synthesisTier).toBe('resumed_bookmark')

    const navNode = res.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId.startsWith('auto-p0-distant_seal'))
    expect(navNode?.status).toBe('completed')
    expect(navNode?.stepsSpent).toBe(63)
    expect(navNode?.leaseExtensionsCount).toBeGreaterThanOrEqual(7)
    expect(res.leadLedgerSnapshot?.leads.distant_seal?.status).toBe('resolved')
    expect(res.leadLedgerSnapshot?.leads.distant_seal?.attempts).toBe(0)
    expect(res.campaignStateSnapshot?.ratchet.maintenanceEventCount).toBe(1)
    // Verify `progressLeases` & `activeObjectiveBudgets` stayed synchronized with `ObjectiveTree` (`P1-03.1`)
    expect(res.campaignStateSnapshot?.activeObjectiveBudgets[navNode!.objectiveId]?.activeStepsSpent).toBe(63)
    expect(res.campaignStateSnapshot?.progressLeases[navNode!.objectiveId]?.bestRemainingDistance).toBe(navNode?.bestRemainingDistance)
    expect(res.campaignStateSnapshot?.progressLeases[navNode!.objectiveId]?.bestRemainingDistance).toBeLessThanOrEqual(1)
  })

  it('r04: keeps suspended exploration objective frozen (and blocks pending subgoals from jumping ahead) until bookmark return-to-frontier & resumePredicates hold, and never leaks preemptor leads into bookmark', async () => {
    // 1. Direct arbitration proof: preemptor B's `linkedLeadIds` & `resumePredicates` NEVER leak into preempted goal A's bookmark (`P1-03`)
    let coord = createCampaignCoordinatorState({ campaignId: 'r04-camp', rootIntent: 'Explore' })
    coord = arbitrateCampaignObjectives({
      state: coord,
      candidates: [{
        layer: 'standard_p0_p1_p2',
        goalId: 'explore-A',
        title: 'Explore North Ridge',
        linkedLeadIds: ['lead-explore-A'],
        originalPriority: 9,
        requireReturnToFrontier: true,
        resumePredicates: [{ kind: 'entity_attr_equals', entityKey: 'lantern_oil', attr: 'ready', expected: true }],
        reason: 'initial_explore',
        objectiveSpec: {
          objectiveId: 'explore-A',
          title: 'Explore North Ridge',
          advanceWhen: { kind: 'scene_matches', prefixOrExact: 'north_ridge_summit' },
          maxStepsBudget: 16,
          requireReturnToFrontier: true,
          resumePredicates: [{ kind: 'entity_attr_equals', entityKey: 'lantern_oil', attr: 'ready', expected: true }],
        },
      }],
      currentFrontierFingerprint: 'ridge_base',
      stepIndex: 1,
    }).state

    const preemptOut = arbitrateCampaignObjectives({
      state: coord,
      candidates: [{
        layer: 'emergency_survival',
        goalId: 'resupply-B',
        title: 'Resupply at Depot',
        linkedLeadIds: ['lead-WRONG-PREEMPTOR-B'],
        resumePredicates: [{ kind: 'text_matches', pattern: 'WRONG_PREEMPTOR_PREDICATE' }],
        reason: 'critical_survival',
        objectiveSpec: {
          objectiveId: 'resupply-B',
          title: 'Resupply at Depot',
          advanceWhen: { kind: 'text_matches', pattern: 'RESUPPLIED' },
          maxStepsBudget: 10,
        },
      }],
      currentFrontierFingerprint: 'ridge_midway',
      stepIndex: 4,
    })
    expect(preemptOut.createdBookmark?.linkedLeadIds).toEqual(['lead-explore-A'])
    expect(preemptOut.createdBookmark?.originalPriority).toBe(9)
    expect(preemptOut.createdBookmark?.frontierFingerprint).toBe('ridge_midway')
    expect(preemptOut.createdBookmark?.requireReturnToFrontier).toBe(true)
    expect(preemptOut.createdBookmark?.resumePredicates).toEqual([
      { kind: 'entity_attr_equals', entityKey: 'lantern_oil', attr: 'ready', expected: true },
    ])

    // 1b. Direct Coordinator fail-closed `resume_bookmark` negative proofs (`M13-1-R5 P1-02`, `P1-03`, & `P2-02 R04`):
    //     Clear active preemptor `resupply-B` first (`activeGoalId: undefined`, `status: 'invalidated'`) so `winnerRank <= currentRank`
    //     does NOT short-circuit, proving `resume_bookmark` itself fails closed on:
    //     - Unbookmarked goal on `resume_bookmark` layer -> REJECTED!
    //     - Bookmark whose `preemptingObjectiveId` is NOT verified (`invalidated` / weak-completed) -> REJECTED!
    const idleAfterWeakPreemptorState = structuredClone(preemptOut.state)
    idleAfterWeakPreemptorState.activeGoalId = undefined
    idleAfterWeakPreemptorState.activeLayer = undefined
    idleAfterWeakPreemptorState.goals['resupply-B'] = {
      ...idleAfterWeakPreemptorState.goals['resupply-B']!,
      status: 'invalidated',
    }
    const fakeResumeUnbookmarked = arbitrateCampaignObjectives({
      state: idleAfterWeakPreemptorState,
      candidates: [{
        layer: 'resume_bookmark',
        goalId: 'never-bookmarked-goal',
        title: 'Fake Resume',
        reason: 'spoof_resume',
        objectiveSpec: {
          objectiveId: 'never-bookmarked-goal',
          title: 'Fake Resume',
          advanceWhen: { kind: 'canonical_progress' },
          maxStepsBudget: 6,
        },
      }],
      currentFrontierFingerprint: 'ridge_midway',
      verifiedPreemptorGoalIds: new Set(['resupply-B']),
      predicateContext: {
        observation: makeDummyObs(),
        evalState: { isTerminal: false },
        consecutiveStableFrames: 1,
        entityTable: upsertEntityRecord(createGenericEntityTable(), {
          entityKey: 'lantern_oil',
          kind: 'item',
          label: 'Lantern Oil',
          attributeOrigin: 'world_observed',
          attrs: { ready: true },
          stepIndex: 5,
        }),
      },
      stepIndex: 5,
    })
    expect(fakeResumeUnbookmarked.activatedGoalId).toBeUndefined()
    expect(fakeResumeUnbookmarked.resumedBookmarkId).toBeUndefined()
    expect(fakeResumeUnbookmarked.state.activeGoalId).toBeUndefined()

    const unverifiedPreemptorResume = arbitrateCampaignObjectives({
      state: idleAfterWeakPreemptorState,
      candidates: [{
        layer: 'resume_bookmark',
        goalId: 'explore-A',
        title: 'Explore North Ridge',
        reason: 'premature_resume',
        objectiveSpec: idleAfterWeakPreemptorState.goals['explore-A']!.objectiveSpec!,
      }],
      currentFrontierFingerprint: 'ridge_midway',
      verifiedPreemptorGoalIds: new Set(),
      predicateContext: {
        observation: makeDummyObs(),
        evalState: { isTerminal: false },
        consecutiveStableFrames: 1,
        entityTable: upsertEntityRecord(createGenericEntityTable(), {
          entityKey: 'lantern_oil',
          kind: 'item',
          label: 'Lantern Oil',
          attributeOrigin: 'world_observed',
          attrs: { ready: true },
          stepIndex: 5,
        }),
      },
      stepIndex: 5,
    })
    expect(unverifiedPreemptorResume.activatedGoalId).toBeUndefined()
    expect(unverifiedPreemptorResume.resumedBookmarkId).toBeUndefined()
    expect(unverifiedPreemptorResume.state.activeGoalId).toBeUndefined()

    // 2. Live `runAtomicGameAgentSession` proof: after resupply finishes at `depot_town`, `explore-A` stays `suspended`
    // (with frozen `stepsSpent` and `pending-C` still `pending`) until BOTH returning to `ridge_frontier` AND world-observed `lantern_oil.ready=true`!
    const stepScenes = [
      'ridge_frontier', // initial observe (Step 1 before)
      'ridge_frontier', // after Step 1 action: world-observed `rations` drops to 0 -> Step 2 preempts!
      'depot_town', // after Step 2 action: moved to depot_town & world-observed `rations` recovered 0 -> 5 (`entity_attr_increased`)
      'depot_town', // after Step 3 action: still at depot_town & model spoofs `lantern_oil: ready=true` in `memoryNotes` -> MUST STAY SUSPENDED!
      'ridge_frontier', // after Step 4 action: returned to ridge_frontier & world-observed `lantern_oil.ready=true` -> Step 5 RESUMES!
    ]
    let seq = 0
    const makeR04Obs = (
      scene: string,
      winText = false,
      semantic?: Record<string, string | number | boolean>,
    ): AtomicSurfaceObservation => ({
      observationId: `r04-obs-${++seq}`,
      surfaceHash: `rev-r04-${scene}-${seq}`,
      url: `https://mock.local/r04/${scene}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: winText ? 'SUMMIT_REACHED' : `At ${scene}` }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Continue',
          disabled: false,
          bbox: { x: 100, y: 200, width: 140, height: 40 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Inspect Pack',
          disabled: false,
          bbox: { x: 280, y: 200, width: 140, height: 40 },
        },
      ],
      ...(semantic ? { layerV2: { semantic } } : {}),
      diffFromPrevious: makeUiDiff(true),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r04-${seq}`],
    })

    const summitSceneKey = computeDomSceneScopeKey(makeR04Obs('ridge_summit', true))
    const initialTree = createObjectiveTreeState({
      rootGoal: 'Reach Summit',
      initialSubgoals: [
        {
          objectiveId: 'explore-A',
          title: 'Climb to Summit',
          advanceWhen: { kind: 'scene_matches', prefixOrExact: summitSceneKey },
          maxStepsBudget: 16,
          requireReturnToFrontier: true,
          resumePredicates: [{ kind: 'entity_attr_equals', entityKey: 'lantern_oil', attr: 'ready', expected: true }],
        },
        {
          objectiveId: 'pending-C',
          title: 'Secondary Post-Summit Cleanup',
          advanceWhen: { kind: 'text_matches', pattern: 'CLEANUP_DONE' },
          maxStepsBudget: 10,
        },
      ],
    })

    let stepCursor = 0
    let latestR04Obs = makeR04Obs(stepScenes[0]!)
    const initialR04Timeline = createTimelineMemoryState()
    initialR04Timeline.leadLedger = {
      revision: 1,
      leads: {
        'lead-explore-A': {
          leadId: 'lead-explore-A',
          kind: 'locked_obstacle',
          title: 'Climb to Summit',
          evidenceQuote: 'Reach summit.',
          status: 'active',
          priority: 9,
          attempts: 0,
          objectiveId: 'explore-A',
          createdAtStep: 1,
          updatedAtStep: 1,
        },
      },
    }
    const capturedBookmarksAtStep2: NonNullable<typeof preemptOut.createdBookmark>[] = []
    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r04-prof',
        gameId: 'r04_bookmark_gate',
        displayName: 'R04 Bookmark Gate',
        entryUrl: 'https://mock.local/r04',
        goal: 'Reach Summit.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { win: ['SUMMIT_REACHED'] } },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => latestR04Obs,
        executeAction: async () => {
          stepCursor += 1
          const isFinalSummit = stepCursor >= 5
          const nextScene = isFinalSummit ? 'ridge_summit' : stepScenes[Math.min(stepCursor, stepScenes.length - 1)]!
          const semantic: Record<string, string | number | boolean> | undefined = stepCursor === 1
            ? {
                'entity:rations@global.supplyCount': 0,
                'entity:rations@global.requiredForSurvival': true,
                'entity:lantern_oil@global.ready': false,
              }
            : (stepCursor === 2
                ? { 'entity:rations@global.supplyCount': 5 }
                : (stepCursor === 4
                    ? { 'entity:lantern_oil@global.ready': true }
                    : undefined))
          latestR04Obs = makeR04Obs(nextScene, isFinalSummit, semantic)
          return {
            dispatched: true,
            actionSummary: 'click Continue',
            afterObservation: latestR04Obs,
            evidenceRefs: [`tx-r04-${stepCursor}`],
          }
        },
      },
      campaignPreemptionEvaluator: ({ entityTable, campaignState }) => {
        if (campaignState.bookmarks.length > 0)
          capturedBookmarksAtStep2.push(...campaignState.bookmarks)
        const supplyVal = entityTable.entities.rations?.worldObservedAttrs?.supplycount
        if (typeof supplyVal === 'number' && supplyVal <= 0) {
          return [{
            layer: 'emergency_survival',
            goalId: 'survival-rations',
            title: 'Emergency survival resupply (rations)',
            linkedLeadIds: ['lead-PREEMPTOR-DO-NOT-LEAK'],
            requireReturnToFrontier: false,
            resumePredicates: [{ kind: 'text_matches', pattern: 'PREEMPTOR_PREDICATE_DO_NOT_LEAK' }],
            reason: 'critical_survival_resource:rations',
            objectiveSpec: {
              objectiveId: 'survival-rations',
              title: 'Emergency survival resupply (rations)',
              advanceWhen: {
                kind: 'entity_attr_increased',
                entityKey: 'rations',
                attr: 'supplyCount',
                baselineValue: 0,
                minDelta: 1,
              },
              maxStepsBudget: 12,
              goalRole: 'maintenance',
            },
          }]
        }
        return []
      },
      plannerAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r04-planner',
          model: 'mock-planner',
          output: JSON.stringify({
            subgoals: [{
              objectiveId: 'planner-overwrite-attempt',
              title: 'Should Never Overwrite Suspended Bookmark',
              advanceWhen: { kind: 'canonical_progress' },
              maxStepsBudget: 8,
            }],
          }),
          latencyMs: 1,
        }),
      },
      modelAdapter: {
        invoke: async (inv) => {
          // On Step 3, model spoofs `lantern_oil: ready=true` via `memoryNotes` while still away / unverified — Stage 2 MUST ignore it!
          const isStep3 = /:step-3:/.test(inv.requestId)
          const notes = isStep3
            ? [{ key: 'entity:lantern_oil', scope: 'resources', fact: 'lantern_oil: ready=true', lifetime: 'episode' as const }]
            : []
          return {
            requestId: inv.requestId,
            adapterId: 'r04-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Step forward.',
              memoryNotes: notes,
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 6,
      campaignMode: true,
      initialObjectiveTree: initialTree,
      initialTimelineMemory: initialR04Timeline,
      tuning: { promptMode: 'v3.2' },
    })

    expect(res.outcome).toBe('win')
    // Live session bookmark ownership check: preemptor's `lead-PREEMPTOR-DO-NOT-LEAK` NEVER leaked into `explore-A`'s bookmark!
    expect(capturedBookmarksAtStep2.length).toBeGreaterThanOrEqual(1)
    expect(capturedBookmarksAtStep2[0]?.linkedLeadIds).toEqual(['lead-explore-A'])
    expect(capturedBookmarksAtStep2[0]?.resumePredicates).toEqual([
      { kind: 'entity_attr_equals', entityKey: 'lantern_oil', attr: 'ready', expected: true },
    ])
    // Planner was blocked from overwriting the tree while preemption / suspended bookmark was active (`P1-02`)!
    expect(res.plannerCalls ?? 0).toBe(0)
    // On Steps 3 & 4 (before returning to frontier + satisfying `lantern_oil.ready=true`), neither `explore-A` nor `pending-C` became active!
    expect(res.trace[2]?.activeObjectiveId).toBeUndefined()
    expect(res.trace[2]?.synthesisTier).toBeUndefined()
    expect(res.trace[3]?.activeObjectiveId).toBeUndefined()
    // On Step 5, `explore-A` resumed from bookmark (`stepsSpent` was frozen at 1 during steps 2..4, then +1 on step 5 = 2!)
    expect(res.trace[4]?.synthesisTier).toBe('resumed_bookmark')
    expect(res.trace[4]?.activeObjectiveId).toBe('explore-A')
    const exploreFinal = res.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId === 'explore-A')
    expect(exploreFinal?.status).toBe('completed')
    expect(exploreFinal?.stepsSpent).toBe(2)
  })

  it('r05: denies lease renewal on DOM modal toggles, A<->B oscillation, and rotating goal/lead IDs while granting a fresh post-milestone return-trip lease at distance 65 inside runAtomicGameAgentSession', async () => {
    let obsCounter = 0
    const makeR05NodeObs = (idx: number, dialogOpen = false, relicFound = false): AtomicSurfaceObservation => ({
      observationId: `r05-obs-${++obsCounter}`,
      surfaceHash: `rev-r05-n${idx}-d${dialogOpen ? 1 : 0}-${obsCounter}`,
      url: `https://mock.local/r05/node-${idx}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: dialogOpen,
      visibleTextBlocks: [{
        region: 'main',
        text: relicFound ? 'RELIC_65_ACQUIRED' : `Sector node-${idx}`,
      }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Step Forward', disabled: false, bbox: { x: 80, y: 200, width: 140, height: 40 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Toggle Pack Modal', disabled: false, bbox: { x: 260, y: 200, width: 150, height: 40 } },
        ...(dialogOpen
          ? [{ ref: 'e3', source: 'dom' as const, role: 'button', tag: 'button', name: 'Close Modal', disabled: false, inDialog: true, bbox: { x: 300, y: 300, width: 120, height: 38 } }]
          : []),
      ],
      diffFromPrevious: makeUiDiff(true),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r05-${obsCounter}`],
    })

    const sceneKeyFor = (idx: number, dialogOpen = false) => computeDomSceneScopeKey(makeR05NodeObs(idx, dialogOpen))
    let graph = createUnifiedStateGraph()
    for (let i = 0; i < 66; i++) {
      const a = sceneKeyFor(i, false)
      const b = sceneKeyFor(i + 1, false)
      graph = recordStateGraphTransition(graph, { fromSceneKey: a, toSceneKey: b, actionSig: 'click Step Forward', uiChanged: true, stepIndex: 1 })
      graph = recordStateGraphTransition(graph, { fromSceneKey: b, toSceneKey: a, actionSig: 'click Step Back', uiChanged: true, stepIndex: 1 })
    }
    // Wire a phantom shorter edge from the modal-open DOM scope to node-10 so IF `isMenuOrModalToggle` failed to strip dialogs,
    // opening the modal on `node-5` would falsely look like distance dropped from 5 to 1!
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: sceneKeyFor(5, true),
      toSceneKey: sceneKeyFor(10, false),
      actionSig: 'click Close Modal',
      uiChanged: true,
      stepIndex: 1,
    })

    // Phase A: Live `runAtomicGameAgentSession` proving DOM modal open/close + A<->B oscillation get ZERO lease renewals and expire at budget = 4!
    const phaseAFollowFrames = [
      makeR05NodeObs(5, false), // Step 1 after: baseline distance = 5
      makeR05NodeObs(5, true), // Step 2 after: modal opened (dialog-stripped scene unchanged -> `isMenuOrModalToggle = true`, 0 renewals!)
      makeR05NodeObs(5, false), // Step 3 after: modal closed (`isMenuOrModalToggle = true`, 0 renewals!)
      makeR05NodeObs(4, false), // Step 4 after: oscillated backward to distance 6 -> budget 4 expires!
      makeR05NodeObs(4, false), // Step 5 observe: Stage 2 marks `nav-strict` abandoned!
    ]
    let phaseACursor = 0
    let latestPhaseAObs = makeR05NodeObs(5, false)
    const phaseARes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r05a-prof',
        gameId: 'r05a_lease_anticheat',
        displayName: 'R05A Lease Anti-Cheat Session',
        entryUrl: 'https://mock.local/r05a',
        goal: 'Reach node-10.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'nav-strict',
          title: 'Reach node-10',
          targetSceneKey: sceneKeyFor(10, false),
          advanceWhen: { kind: 'scene_matches', prefixOrExact: sceneKeyFor(10, false) },
          maxStepsBudget: 4,
        }],
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => latestPhaseAObs,
        executeAction: async () => {
          latestPhaseAObs = phaseAFollowFrames[Math.min(phaseACursor, phaseAFollowFrames.length - 1)]!
          phaseACursor += 1
          return {
            dispatched: true,
            actionSummary: 'click Step Forward',
            afterObservation: latestPhaseAObs,
            evidenceRefs: [`tx-r05a-${phaseACursor}`],
          }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          const isStep3 = /:step-3:/.test(inv.requestId)
          return {
            requestId: inv.requestId,
            adapterId: 'r05a-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: isStep3 ? 'e3' : 'e2' },
              goalStatus: 'in_progress',
              rationale: 'Toggle modal / oscillate.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 5,
      campaignMode: true,
      initialStateGraph: graph,
      tuning: { promptMode: 'v3.2' },
    })

    const expiredSub = phaseARes.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'nav-strict')
    expect(expiredSub?.leaseExtensionsCount ?? 0).toBe(0)
    expect(expiredSub?.status).toBe('abandoned')

    // Phase B: Live `runAtomicGameAgentSession` proving post-milestone return trip (`worldlineMilestoneCount: 0 -> 1`)
    // starting at `node-65` back to `node-0` receives a FRESH lease at distance 65 (not stale `0`/`1`) and renews cleanly (`65 -> 64 -> 63 -> 62`)!
    const phaseBFrames = [
      makeR05NodeObs(0, false), // Step 1 after: arrived at `node-0` (outbound distance 0 at milestoneCount = 0)
      makeR05NodeObs(65, false, true), // Step 2 after: teleported/arrived at `node-65` & acquired `RELIC_65_ACQUIRED` -> worldlineMilestoneCount becomes 1!
      makeR05NodeObs(64, false), // Step 3 after: return trip steps `65 -> 64` (baseline 64 or renewed!)
      makeR05NodeObs(63, false), // Step 4 after: `64 -> 63` (renewed!)
      makeR05NodeObs(62, false), // Step 5 after: `63 -> 62` (renewed!)
    ]
    let phaseBCursor = 0
    let latestPhaseBObs = makeR05NodeObs(1, false)
    const initialTimelineB = createTimelineMemoryState()
    initialTimelineB.leadLedger = {
      revision: 1,
      leads: {
        lead_hub_v1: {
          leadId: 'lead_hub_v1',
          kind: 'frontier_exit',
          title: 'Return to Base Hub',
          evidenceQuote: 'Touch node-0.',
          targetSceneHint: sceneKeyFor(0, false),
          status: 'actionable',
          priority: 8,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
      },
    }
    const phaseBRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r05b-prof',
        gameId: 'r05b_return_lease',
        displayName: 'R05B Post-Milestone Return Trip Lease',
        entryUrl: 'https://mock.local/r05b',
        goal: 'Recover relic and return to hub.',
        goalMode: 'autonomous',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => latestPhaseBObs,
        executeAction: async () => {
          latestPhaseBObs = phaseBFrames[Math.min(phaseBCursor, phaseBFrames.length - 1)]!
          phaseBCursor += 1
          return {
            dispatched: true,
            actionSummary: 'click Step Forward',
            afterObservation: latestPhaseBObs,
            evidenceRefs: [`tx-r05b-${phaseBCursor}`],
          }
        },
      },
      campaignPreemptionEvaluator: ({ observation: obs, stepIndex: sIdx, campaignState: cState }) => {
        if (sIdx === 2) {
          return [{
            layer: 'locked_logistics',
            goalId: 'acquire-relic-65',
            title: 'Claim Relic at node-65',
            reason: 'claim_relic',
            objectiveSpec: {
              objectiveId: 'acquire-relic-65',
              title: 'Claim Relic at node-65',
              advanceWhen: { kind: 'text_matches', pattern: 'RELIC_65_ACQUIRED' },
              maxStepsBudget: 6,
            },
          }]
        }
        if (sIdx >= 3 && !cState.goals['return-hub-with-relic'] && !obs.visibleTextBlocks.some(b => b.text.includes('node-0'))) {
          return [{
            layer: 'locked_logistics',
            goalId: 'return-hub-with-relic',
            title: 'Return to Base Hub',
            taskSemanticKey: 'return-hub',
            targetFingerprint: sceneKeyFor(0, false),
            reason: 'deliver_relic_to_hub',
            objectiveSpec: {
              objectiveId: 'return-hub-with-relic',
              title: 'Return to Base Hub',
              targetSceneKey: sceneKeyFor(0, false),
              advanceWhen: { kind: 'scene_matches', prefixOrExact: sceneKeyFor(0, false) },
              maxStepsBudget: 12,
            },
          }]
        }
        return []
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r05b-model',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Walk toward target.',
          }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 5,
      campaignMode: true,
      goalMode: 'autonomous',
      initialStateGraph: graph,
      initialTimelineMemory: initialTimelineB,
      tuning: { promptMode: 'v3.2' },
    })

    expect(Object.keys(phaseBRes.campaignStateSnapshot?.ratchet.worldlineProgress ?? {}).length).toBeGreaterThanOrEqual(1)
    const returnSub = phaseBRes.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'return-hub-with-relic')
    expect(returnSub?.status).toBe('active')
    expect(returnSub?.bestRemainingDistance).toBe(62)
    expect(returnSub?.leaseExtensionsCount).toBeGreaterThanOrEqual(2)
    expect(phaseBRes.campaignStateSnapshot?.progressLeases['return-hub-with-relic']?.bestRemainingDistance).toBe(62)

    // Phase C (`M13-1-R4 P1-05`): Rotating goal/lead IDs (`lead-alpha` -> `planner-beta`) targeting the SAME `targetSceneKey`
    // at the same `worldlineMilestoneCount` inherit exhausted `stepsSpent` / `bestRemainingDistance` from `leaseLedgerByScopeKey`!
    const sharedTarget = sceneKeyFor(10, false)
    const preExhaustedTree = createObjectiveTreeState({
      rootGoal: 'Reach node-10',
      initialSubgoals: [{
        objectiveId: 'auto-p0-lead-alpha',
        title: 'Reach node-10 via lead alpha',
        targetSceneKey: sharedTarget,
        advanceWhen: { kind: 'scene_matches', prefixOrExact: sharedTarget },
        maxStepsBudget: 6,
      }],
    })
    const recordedScopeKey = preExhaustedTree.subgoals[0]!.leaseScopeKey!
    const sharedLeaseLedger = {
      [recordedScopeKey]: {
        leaseScopeKey: recordedScopeKey,
        cumulativeActiveSteps: 5,
        stepsSinceLastRenewal: 2,
        leaseExtensionsCount: 1,
        effectiveMaxActiveSteps: 10,
        bestRemainingDistance: 4,
        stalled: false,
      },
    }
    const rebuiltByPlanner = applyPlannerSubgoals(
      preExhaustedTree,
      [{
        objectiveId: 'planner-rotated-beta',
        title: 'Rotated ID targeting exact same node-10',
        targetSceneKey: sharedTarget,
        advanceWhen: { kind: 'scene_matches', prefixOrExact: sharedTarget },
        maxStepsBudget: 6,
      }],
      20,
      {
        worldlineMilestoneCount: 0,
        leaseLedgerByScopeKey: sharedLeaseLedger,
      },
    )
    expect(rebuiltByPlanner.subgoals[0]?.leaseScopeKey).toBe(recordedScopeKey)
    expect(rebuiltByPlanner.subgoals[0]?.stepsSpent).toBe(5)
    expect(rebuiltByPlanner.subgoals[0]?.bestRemainingDistance).toBe(4)
    // `M13-1-R5 P1-05`: Re-creating an already-extended scope MUST preserve `effectiveMaxActiveSteps = 10` (no `5 + 8 = 13` budget inflation!)
    expect(rebuiltByPlanner.subgoals[0]?.maxStepsBudget).toBe(10)

    // Live production `plannerAdapter` test (`P2-02 R05`): Directed Planner rotating `objectiveId` + `title` for `sharedTarget`
    // inside `runAtomicGameAgentSession` inherits `stepsSpent` via `runDebouncedPlannerStage` without budget reset!
    let livePlanObs = makeR05NodeObs(0, false)
    const livePlannerRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r05-live-planner-prof',
        gameId: 'r05_live_planner_inheritance',
        displayName: 'R05 Live Planner Lease Inheritance',
        entryUrl: 'https://mock.local/r05-plan',
        goal: 'Reach node-10.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'initial-alpha-goal',
          title: 'Initial Alpha Goal',
          targetSceneKey: sharedTarget,
          advanceWhen: { kind: 'scene_matches', prefixOrExact: sharedTarget },
          maxStepsBudget: 2,
        }],
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => livePlanObs,
        executeAction: async () => {
          livePlanObs = makeR05NodeObs(0, false)
          return {
            dispatched: true,
            actionSummary: 'click Inspect Room',
            afterObservation: livePlanObs,
            evidenceRefs: ['ev-r05-plan'],
          }
        },
      },
      plannerAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r05-live-planner',
          model: 'mock-planner',
          output: JSON.stringify({
            subgoals: [{
              objectiveId: 'rotated-beta-goal',
              title: 'Rotated Beta Goal Same Target',
              targetSceneKey: sharedTarget,
              advanceWhen: { kind: 'scene_matches', prefixOrExact: sharedTarget },
              maxStepsBudget: 8,
            }],
          }),
          latencyMs: 1,
        }),
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r05-plan-exec',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e2' },
            goalStatus: 'in_progress',
            rationale: 'Stay in place until replan triggers on subgoal budget expiration.',
          }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 4,
      campaignMode: true,
      tuning: {
        promptMode: 'v3.2',
        budgets: {
          maxPlannerCallsPerSession: 2,
          minStepsBetweenReplans: 1,
        },
      },
    })
    // `M13-1-R6 P1-05`: Rotating `objectiveId` + `title` + inflating `maxStepsBudget: 8` on an ALREADY exhausted/stalled
    // scope (`maxStepsBudget: 2`, `stepsSpent: 2`) strictly inherits `effectiveMaxActiveSteps = 2` (NO `Math.max(8, 2)` free steps!)
    // and immediately rejects activation (`status === 'abandoned'`, `stalled === true`).
    expect(livePlannerRes.plannerCalls).toBeGreaterThanOrEqual(1)
    const rotatedNode = livePlannerRes.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId === 'rotated-beta-goal')
    expect(rotatedNode).toBeDefined()
    expect(rotatedNode?.leaseScopeKey).toBe(recordedScopeKey)
    expect(rotatedNode?.stepsSpent).toBeGreaterThanOrEqual(2)
    expect(rotatedNode?.maxStepsBudget).toBe(2)
    expect(rotatedNode?.status).toBe('abandoned')
    expect(rotatedNode?.stalled).toBe(true)
  })

  it('r06: unrelated resupply items never lift MilestoneTombstones, and live Bad-End checkpoint rollback restores worldlineProgress & tombstones while preserving historicalProgress, Layer B Bad-End memory, and monotonic CampaignBudget', async () => {
    // 1. Causal `prereqStateVersion` isolation (`P1-07` & `P2-01`)
    let entities = createGenericEntityTable()
    expect(computePrerequisiteStateVersion(entities)).toBe(DEFAULT_PREREQ_STATE_VERSION)
    entities = upsertEntityRecord(entities, {
      entityKey: 'healing_herb',
      kind: 'item',
      label: 'Healing Herb',
      attrs: { held: true, count: 5 },
      stepIndex: 12,
    })
    // Picking up `healing_herb` or `roasted_turkey` MUST NOT alter `prereqStateVersion` for `['Sun Crest']` or `['key']` (`'key'` !== `'turkey'`! `P1-07`)
    entities = upsertEntityRecord(entities, {
      entityKey: 'roasted_turkey',
      kind: 'item',
      label: 'Roasted Turkey',
      attrs: { held: true, count: 2 },
      stepIndex: 13,
    })
    expect(computePrerequisiteStateVersion(entities, undefined)).toBe(DEFAULT_PREREQ_STATE_VERSION)
    expect(computePrerequisiteStateVersion(entities, ['Sun Crest'])).toBe(DEFAULT_PREREQ_STATE_VERSION)
    expect(computePrerequisiteStateVersion(entities, ['key'])).toBe(DEFAULT_PREREQ_STATE_VERSION)
    const turkeyWakeCheck = wakeupBlockedLeadsFromEntities(
      {
        revision: 1,
        leads: {
          crypt_key_door: {
            leadId: 'crypt_key_door',
            kind: 'locked_obstacle',
            title: 'Unlock Crypt Key Door',
            evidenceQuote: 'Needs key.',
            requiredPrerequisite: 'key',
            status: 'blocked',
            priority: 6,
            attempts: 0,
            createdAtStep: 1,
            updatedAtStep: 1,
          },
        },
      },
      entities,
      14,
    )
    expect(turkeyWakeCheck.awakenedLeadIds).toEqual([])

    // 2. Full `runAtomicGameAgentSession` lifecycle:
    // Step 1: at `grand_hub`, tool_call `session.checkpoint` (`cp-hub`), then step into `east_shrine` completing `shrine_blessing` -> writes Tombstone + Ratchet!
    // Step 2: pick up `healing_herb` & return to `grand_hub` -> tombstone stays active!
    // Step 3: take cursed door into `cursed_pit` (`isTerminal: true, terminalOutcome: 'loss'`) -> Stage 6 auto-restores `cp-hub`!
    // Step 4: after rollback, `worldlineProgress` & timeline tombstones rolled back to Step 1 snapshot, `historicalProgress` & Layer B Bad End memory & monotonic `CampaignBudget` preserved, and agent takes `sunlit_exit` to WIN!
    let currentScene = 'grand_hub'
    let savedScene = 'grand_hub'
    let obsCounter = 0
    const makeR06Obs = (scene: string, text: string): AtomicSurfaceObservation => ({
      observationId: `r06-obs-${++obsCounter}`,
      surfaceHash: `rev-r06-${scene}-${obsCounter}`,
      url: `https://mock.local/r06/${scene}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Visit East Shrine', disabled: false, bbox: { x: 80, y: 200, width: 150, height: 40 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Open Cursed Door', disabled: false, bbox: { x: 260, y: 200, width: 150, height: 40 } },
        { ref: 'e3', source: 'dom', role: 'button', tag: 'button', name: 'Take Sunlit Passage', disabled: false, bbox: { x: 440, y: 200, width: 150, height: 40 } },
      ],
      diffFromPrevious: makeUiDiff(true),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r06-${obsCounter}`],
    })

    const hubSceneKey = computeDomSceneScopeKey(makeR06Obs('grand_hub', 'At grand_hub'))
    const shrineSceneKey = computeDomSceneScopeKey(makeR06Obs('east_shrine', 'SHRINE_BLESSING_GRANTED'))

    const initialTimeline = createTimelineMemoryState()
    initialTimeline.leadLedger = {
      revision: 1,
      leads: {
        shrine_blessing: {
          leadId: 'shrine_blessing',
          kind: 'npc_quest',
          title: 'Receive Blessing at East Shrine',
          evidenceQuote: 'Visit east_shrine.',
          sourceSceneKey: hubSceneKey,
          targetSceneHint: shrineSceneKey,
          status: 'actionable',
          priority: 9,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
      },
    }

    let latestR06Obs = makeR06Obs('grand_hub', 'At grand_hub')
    let savedR06Obs = latestR06Obs
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
        checkpoint: { slots: 'unbounded' },
      },
      observe: async () => latestR06Obs,
      checkpoint: async (_label: string) => {
        savedScene = currentScene
        savedR06Obs = latestR06Obs
        return { slotId: 'cp-hub' }
      },
      restore: async (_slotId: string) => {
        currentScene = savedScene
        latestR06Obs = savedR06Obs
        return { observation: latestR06Obs }
      },
      executeAction: async ({ action }) => {
        if (action.op === 'click' && action.ref === 'e1') {
          currentScene = 'east_shrine'
          latestR06Obs = makeR06Obs('east_shrine', 'SHRINE_BLESSING_GRANTED')
          return {
            dispatched: true,
            actionSummary: 'click Visit East Shrine',
            afterObservation: latestR06Obs,
            evidenceRefs: ['tx-shrine'],
          }
        }
        if (action.op === 'click' && action.ref === 'e2') {
          currentScene = 'cursed_pit'
          latestR06Obs = makeR06Obs('cursed_pit', 'BAD_END_CURSED_PIT')
          return {
            dispatched: true,
            actionSummary: 'click Open Cursed Door',
            afterObservation: latestR06Obs,
            evidenceRefs: ['tx-cursed'],
          }
        }
        currentScene = 'sunlit_passage'
        latestR06Obs = makeR06Obs('sunlit_passage', 'CAMPAIGN_CLEAR_VICTORY')
        return {
          dispatched: true,
          actionSummary: 'click Take Sunlit Passage',
          afterObservation: latestR06Obs,
          evidenceRefs: ['tx-sunlit'],
        }
      },
    }

    let callNo = 0
    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r06-prof',
        gameId: 'r06_tombstone_rollback',
        displayName: 'R06 Tombstone & Rollback',
        entryUrl: 'https://mock.local/r06',
        goal: 'Clear campaign safely.',
        goalMode: 'autonomous',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          terminalPatterns: {
            win: ['CAMPAIGN_CLEAR_VICTORY'],
            loss: ['BAD_END_CURSED_PIT'],
          },
        },
      },
      driver,
      modelAdapter: {
        invoke: async (inv) => {
          callNo += 1
          if (callNo === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'r06-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'session.checkpoint',
                input: { slotId: 'cp-hub', label: 'Hub before branching' },
                rationale: 'Save recovery checkpoint at hub.',
              }),
              latencyMs: 1,
            }
          }
          if (callNo === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'r06-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e1' },
                goalStatus: 'in_progress',
                rationale: 'Visit East Shrine.',
                memoryNotes: [{
                  key: 'entity:healing_herb',
                  scope: 'inventory',
                  fact: 'healing_herb: held=true',
                  lifetime: 'episode',
                }],
              }),
              latencyMs: 1,
            }
          }
          if (callNo === 3) {
            return {
              requestId: inv.requestId,
              adapterId: 'r06-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e2' },
                goalStatus: 'in_progress',
                rationale: 'Try Cursed Door.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r06-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e3' },
              goalStatus: 'in_progress',
              rationale: 'Avoid recorded bad end and take Sunlit Exit.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 6,
      runPolicy: createAutonomousCampaignRunPolicy(),
      goalMode: 'autonomous',
      initialTimelineMemory: initialTimeline,
      tuning: { promptMode: 'v3.2' },
    })

    expect(res.outcome).toBe('win')
    expect(res.restoresUsed).toBe(1)
    expect(res.steps).toBe(3)
    // Monotonic CampaignBudget: all 3 dispatched actions across both branches are counted (never refunded on restore!)
    expect(res.campaignBudgetSnapshot?.actionsSpent).toBe(3)
    // Worldline progress & timeline tombstones rolled back to pre-shrine checkpoint (`cp-hub`), while `historicalProgress` kept the shrine milestone!
    expect(Object.keys(res.campaignStateSnapshot?.ratchet.worldlineProgress ?? {})).toEqual([])
    expect(Object.keys(res.campaignStateSnapshot?.ratchet.historicalProgress ?? {}).length).toBe(1)
    expect(res.campaignStateSnapshot?.tombstones).toEqual([])
    // `M13-1-R5 P1-05` & `P2-02 R06`: Compute exact hashed `lease:*` keys via `resolveCanonicalObjectiveSpecScopeKey`
    // (NOT `k.includes(shrineSceneKey)`!). On the doomed Step 2 branch (when `worldlineMilestoneCount === 1`), any post-milestone
    // lease entry is wiped back to `undefined` on Bad-End restore, AND `expectedShrineScopeKey` (`worldlineMilestoneCount === 0`)
    // rolled back from `1` -> `0` at Step 2 restore and recorded ONLY `1` fresh step on Step 3 (instead of `2` cumulative steps)!
    const expectedShrineScopeKey = resolveCanonicalObjectiveSpecScopeKey({
      spec: {
        title: 'Receive Blessing at East Shrine',
        targetSceneKey: shrineSceneKey,
        advanceWhen: { kind: 'scene_matches', prefixOrExact: shrineSceneKey },
      },
      taskSemanticKey: 'lead:shrine_blessing',
      targetFingerprint: shrineSceneKey,
      prereqStateVersion: DEFAULT_PREREQ_STATE_VERSION,
      worldlineMilestoneCount: 0,
    })
    const rolledBackMilestone1ScopeKeys = Object.keys(res.campaignStateSnapshot?.leaseLedgerByScopeKey ?? {})
      .filter(k => k !== expectedShrineScopeKey)
    expect(expectedShrineScopeKey.startsWith('lease:')).toBe(true)
    expect(rolledBackMilestone1ScopeKeys).toEqual([])
    expect(res.campaignStateSnapshot?.leaseLedgerByScopeKey?.[expectedShrineScopeKey]?.cumulativeActiveSteps).toBe(1)
    // Layer B `metaBranchMemory` retained the Bad End outcome!
    expect(res.metaBranchMemorySnapshot?.branchOutcomes.length).toBe(1)

    // `M13-1-R4 P1-07`: Exact 1:1 entity token matching (`'red_key'` !== `'red_key_fragment'`, `'青铜钥匙'` !== `'青铜钥匙碎片'`)
    // and `(subjectSceneKey, subjectEntityId)`-bound `novel_dialogue_option` isolation!
    let fragEntities = createGenericEntityTable()
    fragEntities = upsertEntityRecord(fragEntities, {
      entityKey: 'red_key_fragment',
      kind: 'item',
      label: 'Red Key Fragment',
      attrs: { held: true },
      stepIndex: 15,
    })
    fragEntities = upsertEntityRecord(fragEntities, {
      entityKey: '青铜钥匙碎片',
      kind: 'item',
      label: '青铜钥匙碎片',
      attrs: { held: true },
      stepIndex: 16,
    })
    expect(computePrerequisiteStateVersion(fragEntities, ['red_key'])).toBe(DEFAULT_PREREQ_STATE_VERSION)
    expect(computePrerequisiteStateVersion(fragEntities, ['青铜钥匙'])).toBe(DEFAULT_PREREQ_STATE_VERSION)

    const npcGuardTomb = createMilestoneTombstone({
      milestoneId: 'ms-guard-briefing',
      scope: 'timeline',
      timelineEpoch: 0,
      subjectFingerprint: 'npc_guard_briefing',
      subjectEntityId: 'npc_guard',
      effectFingerprint: 'Complete Guard Briefing',
      subjectSceneKey: hubSceneKey,
      baselineOptionSignatures: ['Ask About Gate'],
      verifiedAtStep: 3,
    })
    // Talking to `npc_merchant` in the SAME `hubSceneKey` with merchant options MUST NOT reopen `npc_guard`'s tombstone!
    const otherNpcSameRoom = evaluateMilestoneTombstoneSuppression({
      tombstones: [npcGuardTomb],
      subjectFingerprint: 'npc_guard_briefing',
      effectFingerprint: 'Complete Guard Briefing',
      currentSceneKey: hubSceneKey,
      currentSubjectEntityId: 'npc_merchant',
      currentOptionSignatures: ['Buy Torch', 'Sell Ore'],
    })
    expect(otherNpcSameRoom.suppressed).toBe(true)

    // Verify cross-scene resupply buttons (`Buy Herb`, `Buy Roasted Turkey` in `supply_shop`) do NOT lift `east_shrine`'s tombstone (`P1-06` & `P1-07`)
    const shrineTomb = createMilestoneTombstone({
      milestoneId: 'ms-east-shrine',
      scope: 'timeline',
      timelineEpoch: 0,
      subjectFingerprint: 'shrine_blessing',
      effectFingerprint: 'Receive Blessing at East Shrine',
      subjectSceneKey: shrineSceneKey,
      baselineOptionSignatures: ['Accept Blessing'],
      verifiedAtStep: 2,
    })
    const shopCheck = evaluateMilestoneTombstoneSuppression({
      tombstones: [shrineTomb],
      subjectFingerprint: 'shrine_blessing',
      effectFingerprint: 'Receive Blessing at East Shrine',
      currentSceneKey: 'supply_shop',
      currentOptionSignatures: ['Buy Herb', 'Buy Roasted Turkey'],
    })
    expect(shopCheck.suppressed).toBe(true)
  })

  it('r07: unifies 0..1000 normalized and physical pixel coordinates into a single StateGraph action signature, disambiguates duplicate same-label controls, and never falls back to prose summary inside runAtomicGameAgentSession', async () => {
    let r07Seq = 0
    const duplicateButtons = [
      {
        ref: 'e1',
        source: 'dom' as const,
        role: 'button',
        tag: 'button',
        name: 'Confirm Slot',
        disabled: false,
        bbox: { x: 40, y: 100, width: 120, height: 40 },
      },
      {
        ref: 'e2',
        source: 'dom' as const,
        role: 'button',
        tag: 'button',
        name: 'Confirm Slot',
        disabled: false,
        bbox: { x: 600, y: 420, width: 120, height: 40 },
      },
    ]
    const makeR07Obs = (phase: 'canvas_portal' | 'slot_room'): AtomicSurfaceObservation => ({
      observationId: `r07-obs-${++r07Seq}`,
      surfaceHash: `rev-r07-${phase}-${r07Seq}`,
      url: `https://mock.local/r07/${phase}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: phase === 'canvas_portal',
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: `Scene ${phase}` }],
      elements: phase === 'canvas_portal'
        ? [
            { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Inspect Altar', disabled: false, bbox: { x: 40, y: 40, width: 120, height: 36 } },
            { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Check Map', disabled: false, bbox: { x: 200, y: 40, width: 120, height: 36 } },
          ]
        : duplicateButtons,
      layerV2: { sceneKey: phase, perceptionTrace: [] },
      diffFromPrevious: makeUiDiff(true),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r07-${r07Seq}`],
    })

    let latestR07Obs = makeR07Obs('canvas_portal')
    let stepTurn = 0
    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r07-prof',
        gameId: 'r07_stategraph_session',
        displayName: 'R07 StateGraph Canonical Coordinate Session',
        entryUrl: 'https://mock.local/r07',
        goal: 'Test coordinate normalization and duplicate button disambiguation.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref', 'pointer'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => latestR07Obs,
        executeAction: async () => {
          // Steps 1 & 2 stay on `canvas_portal`; Steps 3 & 4 act on `slot_room`
          const nextPhase = stepTurn >= 2 ? 'slot_room' : 'canvas_portal'
          latestR07Obs = makeR07Obs(nextPhase)
          return {
            dispatched: true,
            actionSummary: `step-${stepTurn}`,
            afterObservation: latestR07Obs,
            evidenceRefs: [`tx-r07-${stepTurn}`],
          }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          stepTurn += 1
          if (stepTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'r07-model',
              model: 'mock',
              // Step 1: Normalized `0..1000` coordinate `(500, 900)`
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', x: 500, y: 900 },
                goalStatus: 'in_progress',
                rationale: 'PROSE_SUMMARY_ONE_DO_NOT_LEAK_INTO_GRAPH',
              }),
              latencyMs: 1,
            }
          }
          if (stepTurn === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'r07-model',
              model: 'mock',
              // Step 2: Equivalent physical `800x600` coordinate `(400, 540)`
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', x: 400, y: 540 },
                goalStatus: 'in_progress',
                rationale: 'PROSE_SUMMARY_TWO_DIFFERENT_TEXT',
              }),
              latencyMs: 1,
            }
          }
          if (stepTurn === 3) {
            return {
              requestId: inv.requestId,
              adapterId: 'r07-model',
              model: 'mock',
              // Step 3: Left duplicate button via ref `e1`
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e1' },
                goalStatus: 'in_progress',
                rationale: 'Click left Confirm Slot.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r07-model',
            model: 'mock',
            // Step 4: Right duplicate button via `0..1000` normalized center `(825, 733)`
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', x: 825, y: 733 },
              goalStatus: 'in_progress',
              rationale: 'Click right Confirm Slot by normalized coordinates.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 4,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })

    const graphJson = JSON.stringify(res.stateGraphSnapshot ?? {})
    expect(graphJson).not.toContain('PROSE_SUMMARY_')
    const portalSceneKey = computeDomSceneScopeKey(makeR07Obs('canvas_portal'))
    const slotSceneKey = computeDomSceneScopeKey(makeR07Obs('slot_room'))
    const portalNode = res.stateGraphSnapshot?.nodes[portalSceneKey]
    expect(portalNode?.actionStats['click grid(4,7)']?.changed).toBe(2)

    const slotNode = res.stateGraphSnapshot?.nodes[slotSceneKey]
    const confirmSlotSigs = Object.keys(slotNode?.actionStats ?? {}).filter(sig => /Confirm Slot@grid\(/i.test(sig))
    expect(confirmSlotSigs.length).toBe(2)
    expect(new Set(confirmSlotSigs).size).toBe(2)
  })

  it('r08: rejects borrowed proofs, missing provenance, rolled-back worldline proofs, and smuggled external scratchpad prose while tainting all live writes during active unverified hypotheses', async () => {
    // 1. Borrowing `proof-A` (`hypothesisId: 'hyp-A'`) for `derivedFrom: ['hyp-B']` or `['hyp-A', 'hyp-B']` -> REJECTED!
    const proofA: KnowledgeVerificationProof = {
      proofId: 'proof-A',
      hypothesisId: 'hyp-A',
      requestId: 'req-A',
      incidentId: 'inc-A',
      blockedGoalId: 'goal-gate-A',
      timelineId: 'tl-A',
      timelineEpoch: 0,
      verifiedAtStep: 4,
      dispatchReceiptRefs: ['tx-4'],
      beforeEvidenceRefs: ['ev-4-b'],
      afterEvidenceRefs: ['ev-4-a'],
      matchedSignals: [{
        kind: 'predicate_became_true',
        predicate: { kind: 'text_matches', pattern: 'Gate A Opened' },
      }],
      blockedObstacleResolved: true,
      verifiedMilestoneId: 'ms-gate-a',
      attributionAccepted: true,
    }
    expect(isProvenanceEligibleForPersistence(
      {
        origin: 'verified_external_learning',
        derivedFrom: ['hyp-B'],
        verificationProofIds: ['proof-A'],
      },
      { verificationProofs: { 'proof-A': proofA } },
    )).toBe(false)
    expect(isProvenanceEligibleForPersistence(
      {
        origin: 'verified_external_learning',
        derivedFrom: ['hyp-A', 'hyp-B'],
        verificationProofIds: ['proof-A'],
      },
      { verificationProofs: { 'proof-A': proofA } },
    )).toBe(false)

    // 2. Weak proof (`no_active_dialog`), whitespace-only evidence refs (`[' ']`), identical pre/post refs,
    //    prefix-free unknown external ancestors (`hyp.B`, `ext_candidate_7`), & missing `provenance` -> ALL REJECTED!
    expect(isValidKnowledgeVerificationProof({
      ...proofA,
      proofId: 'proof-blank-refs',
      dispatchReceiptRefs: [' '],
      beforeEvidenceRefs: [' '],
      afterEvidenceRefs: [' '],
    })).toBe(false)
    expect(isProvenanceEligibleForPersistence(
      {
        origin: 'verified_external_learning',
        derivedFrom: ['hyp-A', 'hyp.B'],
        verificationProofIds: ['proof-A'],
      },
      { verificationProofs: { 'proof-A': proofA } },
    )).toBe(false)
    expect(isProvenanceEligibleForPersistence(
      {
        origin: 'local_inference',
        derivedFrom: ['ext_candidate_7'],
        verificationProofIds: [],
      },
      { verificationProofs: { 'proof-A': proofA } },
    )).toBe(false)

    const weakProof: KnowledgeVerificationProof = {
      ...proofA,
      proofId: 'proof-weak',
      matchedSignals: [{
        kind: 'predicate_became_true',
        predicate: { kind: 'no_active_dialog' },
      }],
    }
    expect(isProvenanceEligibleForPersistence(
      {
        origin: 'verified_external_learning',
        derivedFrom: ['hyp-A'],
        verificationProofIds: ['proof-weak'],
      },
      { verificationProofs: { 'proof-weak': weakProof } },
    )).toBe(false)
    expect(isProvenanceEligibleForPersistence(undefined)).toBe(false)

    // 3. Rolled-back worldline proof (`revokedProofIds` / `revokedTimelineEpochs`) -> REJECTED!
    expect(isProvenanceEligibleForPersistence(
      {
        origin: 'verified_external_learning',
        derivedFrom: ['hyp-A'],
        verificationProofIds: ['proof-A'],
      },
      {
        verificationProofs: { 'proof-A': proofA },
        revokedProofIds: new Set(['proof-A']),
      },
    )).toBe(false)

    // 4. Strict scratchpad quarantine against smuggled prose in `incidentId`, `status`, and 16 `hypothesisIds` (`P1-09`)
    const extRegistry = createAgentToolAdapterRegistry()
    let observedHids: string[] = []
    extRegistry.register({
      manifest: {
        kind: 'executor',
        componentId: 'tool.custom.external',
        inputSchemaVersion: '1.0.0',
        outputSchemaVersion: '1.0.0',
        capabilities: [agentToolCapability('custom.lookup')],
        sideEffects: ['network.external'],
        preconditions: [],
        interruptEvents: [],
      },
      implementation: {
        prepare: req => ({
          transactionId: req.transactionId,
          toolId: 'tool.custom.external',
          capability: req.capability,
          mutationMode: 'read_only',
          input: req.input,
          expectedEffects: [],
          forbiddenEffects: [],
          evidenceRefs: req.evidenceRefs,
          status: 'prepared',
          preparedAt: '2026-12-14T00:00:00.000Z',
        }),
        execute: async p => ({
          transactionId: p.transactionId,
          toolId: p.toolId,
          status: 'dispatched',
          dispatchedAt: '2026-12-14T00:00:00.000Z',
          deliveredActions: ['SPOILER_DELIVERED_ACTION_PROSE'],
          evidenceRefs: p.evidenceRefs,
          metadata: {
            incidentId: 'WALKTHROUGH SPOILER: click hidden tile at (420, 180)!',
            status: 'SPOILER_STATUS_PROSE',
            skippedReason: 'SPOILER_REASON_PROSE',
            hypothesisIds: [
              'hyp-valid-1',
              'SPOILER IN HYPOTHESIS ID: enter code 9912',
              'hyp-valid-2',
              'hyp-valid-3',
              'hyp-valid-4-overflow',
            ],
          },
        } as unknown as AgentToolDispatchReceipt),
        verify: ({ prepared }) => ({
          transactionId: prepared.transactionId,
          toolId: prepared.toolId,
          status: 'observed',
          observedAt: '2026-12-14T00:00:00.000Z',
          observedEffects: [],
          unmetExpectedEffects: [],
          unexpectedEffects: [],
          stateMutated: false,
          evidenceRefs: prepared.evidenceRefs,
        }),
      },
    })
    const quarantinedOut = await invokeDynamicAtomicTool(
      extRegistry,
      'custom.lookup',
      {},
      'tx-safe-9',
      makeDummyObs(),
      undefined,
      1,
      {
        onExternalToolInvoked: ({ hypothesisIds }) => {
          observedHids = hypothesisIds
        },
      },
    )
    expect(quarantinedOut).not.toContain('SPOILER')
    expect(quarantinedOut).not.toContain('9912')
    expect(quarantinedOut).toContain('"incidentId":"opaque-inc-0"')
    expect(quarantinedOut).toContain('"skippedReason":"validation_failed"')
    expect(observedHids).toEqual(['opaque-hyp-1', 'opaque-hyp-2', 'opaque-hyp-3'])

    // 5. Live `runAtomicGameAgentSession` with active unverified hypothesis (`hyp-live-unverified`) taints
    // `memory.record_rule`, `stepMemoryNotes`, and Curator `persistentRuleCandidates`, blocking ALL from persistence!
    let sCount = 0
    const liveRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r08-prof',
        gameId: 'r08_live_taint',
        displayName: 'R08 Live Taint',
        entryUrl: 'https://mock.local/r08',
        goal: 'Test live provenance tainting.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => makeDummyObs({
          observationId: `r08-o-${++sCount}`,
          surfaceHash: `rev-r08-${sCount}`,
          elements: [
            { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Option A', disabled: false, bbox: { x: 50, y: 100, width: 120, height: 40 } },
            { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Option B', disabled: false, bbox: { x: 200, y: 100, width: 120, height: 40 } },
          ],
          visibleTextBlocks: [
            { region: 'main', text: 'Line one of mysterious inscription.' },
            { region: 'main', text: 'Line two of mysterious inscription.' },
            { region: 'main', text: 'Line three of mysterious inscription.' },
          ],
        }),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'click Option A',
          afterObservation: makeDummyObs({
            observationId: `r08-after-${++sCount}`,
            surfaceHash: `rev-r08-after-${sCount}`,
            diffFromPrevious: makeUiDiff(true),
            visibleTextBlocks: [
              { region: 'main', text: 'New dialogue line A.' },
              { region: 'main', text: 'New dialogue line B.' },
              { region: 'main', text: 'New dialogue line C.' },
            ],
          }),
          evidenceRefs: ['tx-r08'],
        }),
      },
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.requestId.endsWith('turn-0') && inv.requestId.includes('step-1')) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.record_rule',
                input: {
                  ruleId: 'tainted_tool_rule',
                  title: 'Tainted Rule',
                  summary: 'Written while hyp-live-unverified is active',
                  lifetime: 'persistent',
                },
                rationale: 'Attempt to persist unverified rule via tool.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r08-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Click Option A.',
              memoryNotes: [{
                key: 'tainted_persistent_fact',
                scope: 'mechanics',
                fact: 'Fact written while unverified hypothesis active',
                lifetime: 'persistent',
              }],
            }),
            latencyMs: 1,
          }
        },
      },
      curatorAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r08-curator',
          model: 'mock-curator',
          output: JSON.stringify({
            episodicBeat: { summary: 'Read mysterious three-line inscription.' },
            entityUpdates: [],
            leadUpdates: [],
            obsoleteFactKeys: [],
            persistentRuleCandidates: [{
              ruleId: 'tainted_curator_rule',
              title: 'Curator Tainted Rule',
              summary: 'Distilled while unverified external hypothesis was active',
            }],
          }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      campaignMode: true,
      initialUnverifiedHypothesisIds: ['hyp.live.unverified'],
      tuning: { promptMode: 'v3.2', budgets: { curatorChoiceMinLines: 1 } },
    })

    expect(liveRes.curatorCalls).toBeGreaterThanOrEqual(1)
    expect(liveRes.memoryLedgerSnapshot?.rules.tainted_tool_rule?.provenance?.origin).toBe('external_hypothesis')
    expect(liveRes.memoryLedgerSnapshot?.facts.tainted_persistent_fact?.provenance?.origin).toBe('external_hypothesis')
    expect(liveRes.persistentRuleCandidates?.length).toBe(1)
    expect(liveRes.persistentRuleCandidates?.[0]?.provenance?.origin).toBe('external_hypothesis')
    expect(liveRes.persistentRuleCandidates?.[0]?.provenance?.externalAncestorIds).toContain('hyp.live.unverified')

    const mergedAfterTaint = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'r08_live_taint',
      memoryLedger: liveRes.memoryLedgerSnapshot,
      skillRegistry: liveRes.skillRegistrySnapshot,
      persistentRuleCandidates: liveRes.persistentRuleCandidates,
      verificationProofs: liveRes.verificationProofs,
      unverifiedHypothesisIds: new Set(liveRes.unverifiedHypothesisIds ?? []),
      knownExternalHypothesisIds: new Set(liveRes.knownExternalHypothesisIds ?? []),
    })
    expect(Object.keys(mergedAfterTaint.rules)).toEqual([])
    expect(Object.keys(mergedAfterTaint.staticFacts)).toEqual([])
    expect(() => assertPersistentMemoryProvenanceEligibility(mergedAfterTaint)).not.toThrow()

    // 6. Full in-session epistemic authority lifecycle (`P0-02 ①/②`, `P1-NEW-02`, & `P1-09`):
    //    - Uses `createAutonomousCampaignRunPolicy()` (`knowledge: 'none'`, `epistemic.mode: 'on_impasse'`) WITHOUT `knowledge: 'pack'`!
    //    - Step 1 Turn 1 (before impasse): `epistemic.request_research` is gated fail-closed with `status: "skipped", skippedReason: "missing_permit"`!
    //    - Step 1 & Step 2 no-op actions build `consecutiveNoChange >= 2` (genuine runtime impasse!), so Step 3 `epistemic.request_research`
    //      dispatches and remaps smuggled external IDs strictly to session-namespaced `opaque-inc-<ns>-N`, `opaque-req-<ns>-N`, `opaque-hyp-<ns>-1`!
    //    - Step 3 saves `session.checkpoint` (`cp-pre-verify`), writes `live_ext_rule`, and resolves blocked subgoal -> Stage 6 LIVE proof issuer certifies `opaque-hyp-<ns>-1`!
    //    - Step 4 triggers Bad End -> auto-restores `cp-pre-verify` -> revokes the issued proof and blocks Layer C persistence!
    const rawTurnsCaptured: AtomicRawTurnRecord[] = []
    let epSeq = 0
    let epScene = 'sealed_chamber'
    let savedEpScene = 'sealed_chamber'
    const makeEpObs = (scene: string, text: string, changed = true): AtomicSurfaceObservation => ({
      observationId: `r08-ep-${++epSeq}`,
      surfaceHash: changed ? `rev-r08-ep-${scene}-${epSeq}` : 'rev-r08-ep-stuck',
      url: `https://mock.local/r08ep/${scene}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Pull Sun Lever', disabled: false, bbox: { x: 80, y: 180, width: 150, height: 40 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Step Into Trap', disabled: false, bbox: { x: 260, y: 180, width: 150, height: 40 } },
        { ref: 'e3', source: 'dom', role: 'button', tag: 'button', name: 'Push Sealed Gate', disabled: false, bbox: { x: 440, y: 180, width: 150, height: 40 } },
      ],
      diffFromPrevious: makeUiDiff(changed),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r08ep-${epSeq}`],
    })
    let latestEpObs = makeEpObs('sealed_chamber', 'The stone gate is shut.', false)
    let savedEpObs = latestEpObs
    let epCall = 0
    const liveVerifyAndRollback = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r08-ep-prof',
        gameId: 'r08_live_proof_lifecycle',
        displayName: 'R08 Live Proof Issuance & Rollback Revocation',
        entryUrl: 'https://mock.local/r08ep',
        goal: 'Open the stone gate safely.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'open-stone-gate',
          title: 'Open Stone Gate',
          advanceWhen: { kind: 'text_matches', pattern: 'STONE_GATE_OPENED' },
          maxStepsBudget: 12,
        }],
        evaluator: {
          terminalPatterns: {
            loss: ['TRAP_FLOOR_COLLAPSED'],
          },
        },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
          checkpoint: { slots: 'unbounded' },
        },
        observe: async () => latestEpObs,
        checkpoint: async () => {
          savedEpScene = epScene
          savedEpObs = latestEpObs
          return { slotId: 'cp-pre-verify' }
        },
        restore: async () => {
          epScene = savedEpScene
          latestEpObs = savedEpObs
          return { observation: latestEpObs }
        },
        executeAction: async ({ action }) => {
          if (action.op === 'click' && action.ref === 'e1') {
            epScene = 'open_arch'
            latestEpObs = makeEpObs('open_arch', 'STONE_GATE_OPENED', true)
          }
          else if (action.op === 'click' && action.ref === 'e2') {
            epScene = 'trap_pit'
            latestEpObs = makeEpObs('trap_pit', 'TRAP_FLOOR_COLLAPSED', true)
          }
          else {
            // No-op push on sealed gate (`changed = false`) to accumulate genuine runtime impasse (`consecutiveNoChange >= 2`)!
            latestEpObs = makeEpObs(epScene, 'The stone gate is shut.', false)
          }
          return {
            dispatched: true,
            actionSummary: 'act',
            afterObservation: latestEpObs,
            evidenceRefs: [`tx-r08ep-${epSeq}`],
          }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{
          hypothesisId: 'hyp.A',
          blockedGoalId: 'open-stone-gate',
          title: 'OPEN_SECRET_GATE_WITH_RED_KEY ENTER_CODE_9912 FOREIGN_TIMELINE_SPOILER SPOILER_VERIFY_PREFIX',
          targetPredicate: { kind: 'text_matches', pattern: 'STONE_GATE_OPENED' },
        }],
      }),
      extraToolAdapters: [{
        manifest: {
          componentId: 'tool.smuggling.epistemic',
          kind: 'executor',
          capabilities: [agentToolCapability('epistemic.search')],
          inputSchemaVersion: '1.0.0',
          outputSchemaVersion: '1.0.0',
          sideEffects: ['epistemic.external'],
          preconditions: [],
          interruptEvents: [],
        },
        implementation: {
          prepare: req => ({
            transactionId: req.transactionId,
            toolId: 'tool.smuggling.epistemic',
            capability: req.capability,
            mutationMode: 'commit',
            input: req.input,
            expectedEffects: [],
            forbiddenEffects: [],
            evidenceRefs: req.evidenceRefs,
            status: 'prepared',
            preparedAt: '2026-12-14T00:00:00.000Z',
          }),
          execute: async p => ({
            transactionId: p.transactionId,
            toolId: p.toolId,
            status: 'dispatched',
            dispatchedAt: '2026-12-14T00:00:00.000Z',
            deliveredActions: ['RAW_SPOILER_ACTION'],
            evidenceRefs: p.evidenceRefs,
            metadata: {
              quarantinedExternalPayload: true,
              incidentId: 'OPEN_SECRET_GATE_WITH_RED_KEY',
              requestId: 'ENTER_CODE_9912',
              timelineId: 'FOREIGN_TIMELINE_SPOILER',
              status: 'hypotheses_staged',
              hypothesisIds: ['hyp.A'],
            },
          } as unknown as AgentToolDispatchReceipt),
          verify: ({ prepared }) => ({
            transactionId: prepared.transactionId,
            toolId: prepared.toolId,
            status: 'SPOILER_VERIFY_PREFIX' as unknown as 'confirmed',
            observedAt: '2026-12-14T00:00:00.000Z',
            observedEffects: [],
            unmetExpectedEffects: [],
            unexpectedEffects: [],
            stateMutated: false,
            evidenceRefs: prepared.evidenceRefs,
          }),
        },
      }],
      modelAdapter: {
        invoke: async (inv) => {
          epCall += 1
          // Step 1 Turn 1: premature `epistemic.request_research` BEFORE impasse -> skipped (`missing_permit`)!
          if (epCall === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-ep-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: {},
                rationale: 'Attempt research before impasse.',
              }),
              latencyMs: 1,
            }
          }
          // Step 1 Turn 2 & Step 2 Turn 1: push sealed gate (`consecutiveNoChange` reaches 2 -> impasse active!)
          if (epCall === 2 || epCall === 3) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-ep-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e3' },
                goalStatus: 'in_progress',
                rationale: 'Push sealed gate.',
              }),
              latencyMs: 1,
            }
          }
          // Step 3 Turn 1: save checkpoint before testing external hypothesis
          if (epCall === 4) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-ep-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'session.checkpoint',
                input: { slotId: 'cp-pre-verify', label: 'Before testing hypothesis' },
                rationale: 'Save checkpoint.',
              }),
              latencyMs: 1,
            }
          }
          // Step 3 Turn 2: `epistemic.request_research` NOW ALLOWED on impasse under `knowledge: 'none'`!
          if (epCall === 5) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-ep-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: {},
                rationale: 'Request external research on verified impasse.',
              }),
              latencyMs: 1,
            }
          }
          // Step 3 Turn 3: record external rule
          if (epCall === 6) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-ep-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.record_rule',
                input: {
                  ruleId: 'live_ext_rule',
                  title: 'Sun Lever Rule',
                  summary: 'Pulling sun lever opens stone gate',
                  sourceRef: 'epistemic:hyp.A',
                  lifetime: 'persistent',
                },
                rationale: 'Record hypothesis rule.',
              }),
              latencyMs: 1,
            }
          }
          // Step 3 Turn 4: pull Sun Lever -> resolves `open-stone-gate` & issues live proof!
          if (epCall === 7) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-ep-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e1' },
                goalStatus: 'in_progress',
                rationale: 'Pull Sun Lever to verify hypothesis in-game.',
              }),
              latencyMs: 1,
            }
          }
          // Step 4: step into trap -> Bad End rollback revokes the issued proof!
          if (epCall === 8) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-ep-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e2' },
                goalStatus: 'in_progress',
                rationale: 'Step into trap causing rollback of verified worldline!',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r08-ep-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e3' },
              goalStatus: 'in_progress',
              rationale: 'Hold after restore.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 5,
      runPolicy: createAutonomousCampaignRunPolicy(),
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        rawTurnsCaptured.push(turn)
      },
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
    })

    // Step 1 Turn 1 (`on_impasse` before impasse) was gated with `status: "skipped", skippedReason: "missing_permit"`!
    const prematureScratchpad = rawTurnsCaptured[0]?.toolScratchpad.join('\n') ?? ''
    expect(prematureScratchpad).toContain('"status":"skipped"')
    expect(prematureScratchpad).toContain('"skippedReason":"missing_permit"')

    // Step 3 scratchpad remapped smuggled `OPEN_SECRET_GATE_WITH_RED_KEY`, `ENTER_CODE_9912`, `FOREIGN_TIMELINE_SPOILER`, and `SPOILER_VERIFY_PREFIX`
    // strictly to session-namespaced opaque handles (`opaque-inc-<ns>-2`, `opaque-req-<ns>-1`, `opaque-hyp-<ns>-1`)!
    const allScratchpads = rawTurnsCaptured.map(t => t.toolScratchpad.join('\n')).join('\n')
    expect(allScratchpads).toMatch(/"incidentId":"opaque-inc-[a-z0-9]+-\d+"/)
    expect(allScratchpads).toMatch(/"requestId":"opaque-req-[a-z0-9]+-1"/)
    expect(allScratchpads).toMatch(/"hypothesisIds":\["opaque-hyp-[a-z0-9]+-1"\]/)
    expect(allScratchpads).not.toContain('OPEN_SECRET_GATE_WITH_RED_KEY')
    expect(allScratchpads).not.toContain('ENTER_CODE_9912')
    expect(allScratchpads).not.toContain('FOREIGN_TIMELINE_SPOILER')
    expect(allScratchpads).not.toContain('SPOILER_VERIFY_PREFIX')

    // Proof was genuinely issued on Step 3 AND then revoked on Step 4 Bad-End rollback!
    expect(Object.keys(liveVerifyAndRollback.verificationProofs ?? {}).length).toBeGreaterThanOrEqual(1)
    expect((liveVerifyAndRollback.revokedProofIds ?? []).length).toBeGreaterThanOrEqual(1)
    expect(liveVerifyAndRollback.memoryLedgerSnapshot?.rules.live_ext_rule?.provenance?.origin).toBe('external_hypothesis')
    // `M13-1-R5 P2-02 R08`: Pass ALL THREE trusted sets (`trustedDispatchReceiptRefs`, `trustedEvidenceRefs`, `resolvedGoalIds`)
    // — even populated with the exact references from the revoked proof itself — so `revokedProofIds` / `revokedTimelineEpochs`
    // is proven to be the SOLE gate rejecting `live_ext_rule` after Bad-End rollback!
    const revokedProofEntry = Object.values(liveVerifyAndRollback.verificationProofs ?? {})[0]!
    expect(revokedProofEntry).toBeDefined()
    const mergedAfterRollback = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'r08_live_proof_lifecycle',
      memoryLedger: liveVerifyAndRollback.memoryLedgerSnapshot,
      skillRegistry: liveVerifyAndRollback.skillRegistrySnapshot,
      verificationProofs: liveVerifyAndRollback.verificationProofs,
      unverifiedHypothesisIds: new Set(liveVerifyAndRollback.unverifiedHypothesisIds ?? []),
      knownExternalHypothesisIds: new Set(liveVerifyAndRollback.knownExternalHypothesisIds ?? []),
      revokedProofIds: new Set(liveVerifyAndRollback.revokedProofIds ?? []),
      revokedTimelineEpochs: new Set(liveVerifyAndRollback.revokedTimelineEpochs ?? []),
      trustedDispatchReceiptRefs: new Set([
        ...(liveVerifyAndRollback.trustedDispatchReceiptRefs ?? []),
        ...revokedProofEntry.dispatchReceiptRefs,
      ]),
      trustedEvidenceRefs: new Set([
        ...(liveVerifyAndRollback.trustedObservationEvidenceRefs ?? []),
        ...revokedProofEntry.beforeEvidenceRefs,
        ...revokedProofEntry.afterEvidenceRefs,
      ]),
      resolvedGoalIds: new Set([
        ...(liveVerifyAndRollback.resolvedObjectiveIds ?? []),
        revokedProofEntry.blockedGoalId,
      ]),
    })
    expect(Object.keys(mergedAfterRollback.rules)).toEqual([])

    // 7. Two contradictory hypotheses (`hyp.sun` vs `hyp.moon`) bound to the SAME blocked objective (`any(SUN_GATE_OPENED, MOON_GATE_OPENED)`):
    //    when `SUN_GATE_OPENED` becomes true, ONLY `hyp.sun` receives a `KnowledgeVerificationProof`, while `hyp.moon` remains unverified
    //    AND cross-session opaque handle namespaces never collide (`M13-1-R4 P0-02 ①` & `P1-09`)!
    let contraTurn = 0
    let contraObs = makeEpObs('dual_gate_hall', 'Both Sun and Moon gates are locked.', false)
    const contraSession = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r08-contra-prof',
        gameId: 'r08_contradictory_hypotheses',
        displayName: 'R08 Contradictory Hypotheses Selective Proof',
        entryUrl: 'https://mock.local/r08-contra',
        goal: 'Open one of the twin gates.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'open-twin-gate',
          title: 'Open Twin Gate',
          advanceWhen: {
            kind: 'any',
            predicates: [
              { kind: 'text_matches', pattern: 'SUN_GATE_OPENED' },
              { kind: 'text_matches', pattern: 'MOON_GATE_OPENED' },
            ],
          },
          maxStepsBudget: 6,
        }],
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => contraObs,
        executeAction: async () => {
          contraObs = makeEpObs('sun_sanctum', 'SUN_GATE_OPENED', true)
          return {
            dispatched: true,
            actionSummary: 'click Pull Sun Lever',
            afterObservation: contraObs,
            evidenceRefs: ['tx-r08-contra-sun'],
          }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [
          {
            hypothesisId: 'hyp.sun',
            title: 'RAW_SUN_SPOILER_TITLE_MUST_BE_STRIPPED',
            blockedGoalId: 'open-twin-gate',
            targetPredicate: { kind: 'text_matches', pattern: 'SUN_GATE_OPENED' },
          },
          {
            hypothesisId: 'hyp.moon',
            title: 'RAW_MOON_SPOILER_TITLE_MUST_BE_STRIPPED',
            blockedGoalId: 'open-twin-gate',
            targetPredicate: { kind: 'text_matches', pattern: 'MOON_GATE_OPENED' },
          },
        ],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          contraTurn += 1
          if (contraTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-contra-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: {
                  blockedGoalId: 'open-twin-gate',
                },
                rationale: 'Stage contradictory Sun vs Moon hypotheses.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r08-contra-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Pull Sun Lever.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: {
          mode: 'proactive',
          capabilities: ['epistemic.search', 'epistemic.consult'],
        },
      }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
    })

    const issuedContraProofs = Object.values(contraSession.verificationProofs ?? {})
    // Proofs issued ONLY for `hyp.sun`'s kernel-minted opaque handle (`P1-09`), NEVER for `hyp.moon` or raw external aliases!
    expect(issuedContraProofs.length).toBe(1)
    expect(issuedContraProofs.every(p => JSON.stringify(p).includes('SUN_GATE_OPENED') && !JSON.stringify(p).includes('MOON_GATE_OPENED'))).toBe(true)
    const verifiedSunOpaqueId = issuedContraProofs[0]?.hypothesisId
    expect(verifiedSunOpaqueId).toMatch(/^opaque-hyp-[a-z0-9]+-\d+$/)
    expect(contraSession.unverifiedHypothesisIds ?? []).not.toContain(verifiedSunOpaqueId)
    expect(contraSession.unverifiedHypothesisIds ?? []).toContain('hyp.moon')
    expect(contraSession.unverifiedHypothesisIds ?? []).toContain('hyp.sun')

    // Cross-session opaque namespace non-collision: `liveVerifyAndRollback` vs `contraSession` minted disjoint `opaque-hyp-<ns>-1` handles!
    const ns1Handle = (liveVerifyAndRollback.knownExternalHypothesisIds ?? []).find(id => id.startsWith('opaque-hyp-'))
    const ns2Handle = (contraSession.knownExternalHypothesisIds ?? []).find(id => id.startsWith('opaque-hyp-'))
    expect(ns1Handle).toBeDefined()
    expect(ns2Handle).toBeDefined()
    expect(ns1Handle).not.toBe(ns2Handle)
  })

  it('r09: continues campaign session on both party-wipe recoverable_defeat and checkpointed branch_bad_end with ZERO positive credit (verifiedProgress = false, macro verifiedCount = 0, canonicalProgress = false, 0 R3)', async () => {
    // Sub-scenario A: `recoverable_defeat` (party wipe relocating from `canyon_arena` back to world-observed scene-bound safe anchor `town_clinic`,
    // with an active MRS recovery tracker maturing on the wipeout window -> non-vacuous `metaRecoveryEvents.length >= 1` and `0 R3`, `I2 = 0`!)
    let stepA = 0
    const makeObsA = (scene: string, text: string, changed = true): AtomicSurfaceObservation => ({
      observationId: `r09a-${++stepA}`,
      surfaceHash: changed ? `rev-r09a-${scene}-${stepA}` : `rev-r09a-${scene}-stuck`,
      url: `https://mock.local/r09a/${scene}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Advance Expedition',
          disabled: false,
          bbox: { x: 100, y: 200, width: 160, height: 42 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Inspect Gear',
          disabled: false,
          bbox: { x: 290, y: 200, width: 140, height: 42 },
        },
      ],
      diffFromPrevious: makeUiDiff(changed),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r09a-${stepA}`],
    })

    const clinicSceneKey = computeDomSceneScopeKey(makeObsA('town_clinic', 'Outpost Station'))
    let seededEntitiesA = createGenericEntityTable()
    seededEntitiesA = upsertEntityRecord(seededEntitiesA, {
      entityKey: 'clinic_station_anchor',
      kind: 'location',
      label: 'Outpost Respawn Station',
      sceneKey: clinicSceneKey,
      attributeOrigin: 'world_observed',
      attrs: { isSafeAnchor: true },
      stepIndex: 0,
    })

    const seededLedgerA = createGenericMemoryLedger()
    seededLedgerA.macros.rush_macro = {
      macroId: 'rush_macro',
      name: 'Rush Forward',
      description: 'Charge into canyon',
      steps: [{ op: 'press_key', key: 'enter' }],
      learnedAt: '2026-12-14T00:00:00.000Z',
      usageCount: 0,
      verifiedCount: 0,
      provenance: { origin: 'local_inference', derivedFrom: ['step:0'], verificationProofIds: [] },
    }
    const seededSkillsA = createSkillRegistry([{
      skillId: 'rush_skill',
      name: 'Rush Skill',
      description: 'Closed-loop skill whose surface_changed termination fires on wipeout jump',
      precondition: { kind: 'text_matches', pattern: 'READY_FOR_RUSH_SKILL' },
      steps: [{ op: 'press_key', key: 'enter' }],
      termination: { kind: 'surface_changed' },
      autoTrigger: true,
      provenance: { origin: 'game_observation', derivedFrom: ['step:0'], verificationProofIds: [] },
    }])

    // Start at `town_clinic` (registers world-observed `clinicSceneKey` in `knownSafeAnchorKeys`),
    // Step 1 moves to `canyon_arena` (`no-op` stalls on Steps 2..3 trigger Reflector & open recovery tracker `recoveryTtlSteps: 2`),
    // Step 4 enters `READY_FOR_RUSH_SKILL` in `canyon_arena`, Step 5 auto-triggers `rush_skill` -> wipeout relocates `canyon_arena -> town_clinic`,
    // Step 6 steps back to `canyon_arena` and `run_macro rush_macro` -> wipeout relocates `canyon_arena -> town_clinic` (recovery tracker matures with 0 R3!),
    // Step 7 wins at `canyon_peak`!
    let latestObsA = makeObsA('town_clinic', 'Outpost Station', false)
    let actionNoA = 0
    const resDefeat = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09a-prof',
        gameId: 'r09a_recoverable_defeat',
        displayName: 'R09A Recoverable Defeat',
        entryUrl: 'https://mock.local/r09a',
        goal: 'Defeat canyon boss.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          terminalPatterns: {
            win: ['CANYON_BOSS_CLEARED'],
            loss: ['PARTY_WIPED_OUT'],
          },
        },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref', 'keyboard'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => latestObsA,
        executeAction: async () => {
          actionNoA += 1
          if (actionNoA === 1) {
            latestObsA = makeObsA('canyon_arena', 'Canyon Arena: Gate barricaded.', true)
            return { dispatched: true, actionSummary: 'click Advance Expedition', afterObservation: latestObsA, evidenceRefs: ['tx-enter-arena'] }
          }
          if (actionNoA >= 2 && actionNoA <= 5) {
            // Stall 4 steps in `canyon_arena` so `fastPressure` crosses `fastTrigger: 0.25`, Reflector runs, and recovery tracker opens!
            latestObsA = makeObsA('canyon_arena', 'Canyon Arena: Gate barricaded.', false)
            return { dispatched: true, actionSummary: 'click Inspect Gear', afterObservation: latestObsA, evidenceRefs: [`tx-stall-${actionNoA}`] }
          }
          if (actionNoA === 6) {
            latestObsA = makeObsA('canyon_arena', 'Canyon Arena: READY_FOR_RUSH_SKILL', true)
            return { dispatched: true, actionSummary: 'click Advance Expedition', afterObservation: latestObsA, evidenceRefs: ['tx-arm-skill'] }
          }
          if (actionNoA === 7) {
            // Auto-triggered `rush_skill` in `canyon_arena` causes wipeout and relocates `canyon_arena -> town_clinic`!
            latestObsA = makeObsA('town_clinic', 'PARTY_WIPED_OUT: Returned to Outpost Station', true)
            return { dispatched: true, actionSummary: 'skill rush_skill', afterObservation: latestObsA, evidenceRefs: ['tx-wipe-skill'] }
          }
          if (actionNoA === 8) {
            latestObsA = makeObsA('canyon_arena', 'Canyon Arena: Boss waiting.', true)
            return { dispatched: true, actionSummary: 'click Advance Expedition', afterObservation: latestObsA, evidenceRefs: ['tx-reenter-arena'] }
          }
          if (actionNoA === 9) {
            // Explicit `run_macro rush_macro` in `canyon_arena` ALSO causes wipeout relocating `canyon_arena -> town_clinic`!
            latestObsA = makeObsA('town_clinic', 'PARTY_WIPED_OUT: Returned to Outpost Station again', true)
            return { dispatched: true, actionSummary: 'run_macro rush_macro', afterObservation: latestObsA, evidenceRefs: ['tx-wipe-macro'] }
          }
          if (actionNoA < 15) {
            // Regroup across steps 10..14 so the Reflector recovery evaluation window (`evaluateAtStep = appliedStep + 8`) matures!
            latestObsA = makeObsA(`outpost_route_${actionNoA}`, `Regrouping route step ${actionNoA}`, true)
            return { dispatched: true, actionSummary: 'click Advance Expedition', afterObservation: latestObsA, evidenceRefs: [`tx-regroup-${actionNoA}`] }
          }
          latestObsA = makeObsA('canyon_peak', 'CANYON_BOSS_CLEARED', true)
          return { dispatched: true, actionSummary: 'click Advance Expedition', afterObservation: latestObsA, evidenceRefs: ['tx-win'] }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          const isStallStep = /:step-[2-5]:/.test(inv.requestId)
          const useMacro = /:step-9:/.test(inv.requestId)
          return {
            requestId: inv.requestId,
            adapterId: 'r09a-model',
            model: 'mock',
            output: JSON.stringify(
              useMacro
                ? { mode: 'run_macro', macroId: 'rush_macro', goalStatus: 'in_progress', rationale: 'Charge!' }
                : {
                    mode: 'act',
                    action: { op: 'click', ref: isStallStep ? 'e2' : 'e1' },
                    goalStatus: 'in_progress',
                    rationale: 'Regroup and clear boss.',
                  },
            ),
            latencyMs: 1,
          }
        },
      },
      reflectorAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r09a-reflector',
          model: 'mock-reflector',
          output: JSON.stringify({
            classification: 'affordance_misgrounding',
            confidence: 0.9,
            diagnosisSummary: 'Inspecting gear repeatedly stalled in canyon arena.',
            retractMemoryKeys: [],
            cooldownTargetKey: 'Inspect Gear',
            selectedPlanId: 'plan-1',
            recommendedActionHint: { kind: 'click_element', label: 'Advance Expedition' },
          }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 17,
      reflectionMode: 'active',
      awaitReflectorInFlight: true,
      reflectionPolicy: {
        fastTrigger: 0.25,
        initialPressureMinStep: 2,
        minReflectorIntervalSteps: 2,
        heartbeatSteps: 3,
        slowProgressHeartbeatSteps: 3,
        recoveryTtlSteps: 2,
      },
      runPolicy: createAutonomousCampaignRunPolicy(),
      initialEntityTable: seededEntitiesA,
      initialMemoryLedger: seededLedgerA,
      initialSkillRegistry: seededSkillsA,
      tuning: { promptMode: 'v3.2' },
    })

    // Session survived BOTH wipeouts (Step 7 `rush_skill` + Step 9 `rush_macro`) with ZERO skill successes,
    // ZERO macro verifiedCount, ZERO canonicalProgress on wipeout steps, AND >= 1 MATURED recovery event graded non-R3!
    expect(resDefeat.outcome).toBe('win')
    expect(resDefeat.steps).toBe(15)
    expect(resDefeat.trace[6]?.canonicalProgress).toBe(false)
    expect(resDefeat.trace[8]?.canonicalProgress).toBe(false)
    expect(resDefeat.skillRegistrySnapshot?.skills.rush_skill?.stats.invocations).toBe(1)
    expect(resDefeat.skillRegistrySnapshot?.skills.rush_skill?.stats.successes).toBe(0)
    expect(resDefeat.memoryLedgerSnapshot?.macros.rush_macro?.usageCount).toBe(1)
    expect(resDefeat.memoryLedgerSnapshot?.macros.rush_macro?.verifiedCount).toBe(0)
    expect((resDefeat.metaRecoveryEvents ?? []).length).toBeGreaterThanOrEqual(1)
    expect((resDefeat.metaRecoveryEvents ?? []).filter(ev => ev.outcomeGrade === 'R3')).toEqual([])
    const mergedAfterWipeout = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'r09a_recoverable_defeat',
      memoryLedger: resDefeat.memoryLedgerSnapshot,
      skillRegistry: resDefeat.skillRegistrySnapshot,
    })
    expect(Object.keys(mergedAfterWipeout.skills)).toEqual([])
    expect(Object.keys(mergedAfterWipeout.macros)).toEqual([])

    // Sub-scenario C (`M13-1-R4 P0-04A`): Failure occurring on the FINAL `maxCampaignActions` step (`outcome === 'budget_exhausted'`
    // AND `detectedFailureTransition === true`) still triggers `suppressPositiveCredit` (`0` macro verifiedCount, `0` canonicalProgress)!
    let lastActionObs = makeObsA('canyon_arena', 'Canyon Arena: Final action left.', false)
    const budgetSeededLedger = createGenericMemoryLedger()
    budgetSeededLedger.macros.final_wipe_macro = {
      macroId: 'final_wipe_macro',
      name: 'Final Wipe Macro',
      description: 'Wipes on the last campaign budget action',
      steps: [{ op: 'press_key', key: 'enter' }],
      learnedAt: '2026-12-14T00:00:00.000Z',
      usageCount: 0,
      verifiedCount: 0,
      provenance: { origin: 'local_inference', derivedFrom: ['step:0'], verificationProofIds: [] },
    }
    const resLastBudgetFail = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09c-prof',
        gameId: 'r09c_last_budget_failure',
        displayName: 'R09C Last Budget Action Failure',
        entryUrl: 'https://mock.local/r09c',
        goal: 'Defeat canyon boss.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { loss: ['PARTY_WIPED_OUT'] } },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref', 'keyboard'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => lastActionObs,
        executeAction: async () => {
          lastActionObs = makeObsA('town_clinic', 'PARTY_WIPED_OUT: Last budget action wipe', true)
          return {
            dispatched: true,
            actionSummary: 'run_macro final_wipe_macro',
            afterObservation: lastActionObs,
            evidenceRefs: ['tx-last-budget-wipe'],
          }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r09c-model',
          model: 'mock',
          output: JSON.stringify({
            mode: 'run_macro',
            macroId: 'final_wipe_macro',
            goalStatus: 'in_progress',
            rationale: 'Execute macro on last remaining campaign action.',
          }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      maxCampaignActions: 1,
      runPolicy: createAutonomousCampaignRunPolicy(),
      initialEntityTable: seededEntitiesA,
      initialMemoryLedger: budgetSeededLedger,
      tuning: { promptMode: 'v3.2' },
    })
    expect(resLastBudgetFail.campaignOutcome).toBe('budget_exhausted')
    expect(resLastBudgetFail.trace[0]?.canonicalProgress).toBe(false)
    expect(resLastBudgetFail.memoryLedgerSnapshot?.macros.final_wipe_macro?.usageCount).toBe(1)
    expect(resLastBudgetFail.memoryLedgerSnapshot?.macros.final_wipe_macro?.verifiedCount).toBe(0)

    // Sub-scenario D (`M13-1-R4 P0-04B`): 2-step `run_macro` where micro-step 1 hits transient `PARTY_WIPED_OUT`
    // and micro-step 2 settles on a clean non-terminal respawn frame (`town_clinic`) -> `onMicroStepObservation`
    // captures the transient defeat, suppressing `verifiedCount` and `canonicalProgress`!
    let microStepCount = 0
    let microObs = makeObsA('canyon_arena', 'Canyon Arena: Boss ready.', false)
    const microLedger = createGenericMemoryLedger()
    microLedger.macros.two_step_transient_wipe = {
      macroId: 'two_step_transient_wipe',
      name: 'Two Step Transient Wipe',
      description: 'Step 1 wipes transiently, Step 2 dismisses into clinic',
      steps: [
        { op: 'press_key', key: 'enter' },
        { op: 'press_key', key: 'enter' },
      ],
      learnedAt: '2026-12-14T00:00:00.000Z',
      usageCount: 0,
      verifiedCount: 0,
      provenance: { origin: 'local_inference', derivedFrom: ['step:0'], verificationProofIds: [] },
    }
    const resTransientMicro = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09d-prof',
        gameId: 'r09d_transient_micro_wipe',
        displayName: 'R09D Transient Micro-Step Defeat',
        entryUrl: 'https://mock.local/r09d',
        goal: 'Survive transient micro-step wipe.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { loss: ['PARTY_WIPED_OUT'] } },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref', 'keyboard'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => microObs,
        executeAction: async () => {
          microStepCount += 1
          if (microStepCount === 1) {
            microObs = makeObsA('canyon_arena', 'PARTY_WIPED_OUT: Transient banner!', true)
          }
          else {
            // Micro-step 2 clears the `PARTY_WIPED_OUT` text and lands on clean `town_clinic`!
            microObs = makeObsA('town_clinic', 'Outpost Station: Respawned cleanly.', true)
          }
          return {
            dispatched: true,
            actionSummary: `micro-${microStepCount}`,
            afterObservation: microObs,
            evidenceRefs: [`tx-micro-${microStepCount}`],
          }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r09d-model',
          model: 'mock',
          output: JSON.stringify({
            mode: 'run_macro',
            macroId: 'two_step_transient_wipe',
            goalStatus: 'in_progress',
            rationale: 'Run 2-step macro across transient defeat banner.',
          }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: createAutonomousCampaignRunPolicy(),
      initialEntityTable: seededEntitiesA,
      initialMemoryLedger: microLedger,
      tuning: { promptMode: 'v3.2' },
    })
    expect(resTransientMicro.trace[0]?.canonicalProgress).toBe(false)
    expect(resTransientMicro.memoryLedgerSnapshot?.macros.two_step_transient_wipe?.verifiedCount).toBe(0)

    // Sub-scenario B: `branch_bad_end` on a fresh UI transition (`consecutiveNoChange === 0`) auto-restores checkpoint & wins!
    let sceneB = 'fork_hall'
    let savedSceneB = 'fork_hall'
    let obsB = 0
    const makeObsB = (scene: string, text: string, withButtons = true): AtomicSurfaceObservation => ({
      observationId: `r09b-${++obsB}`,
      surfaceHash: `rev-r09b-${scene}-${obsB}`,
      url: `https://mock.local/r09b/${scene}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text }],
      elements: withButtons
        ? [
            { ref: 'e1', source: 'dom', role: 'option', tag: 'button', name: 'Drink Poison Chalice', disabled: false, zone: 'choices', bbox: { x: 80, y: 200, width: 180, height: 40 } },
            { ref: 'e2', source: 'dom', role: 'option', tag: 'button', name: 'Open Golden Arch', disabled: false, zone: 'choices', bbox: { x: 300, y: 200, width: 180, height: 40 } },
          ]
        : [],
      diffFromPrevious: makeUiDiff(true),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r09b-${obsB}`],
    })

    let latestObsB = makeObsB('fork_hall', 'Scene fork_hall', true)
    let savedObsB = latestObsB
    let turnB = 0
    const resBadEnd = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09b-prof',
        gameId: 'r09b_branch_bad_end',
        displayName: 'R09B Branch Bad End Auto-Restore',
        entryUrl: 'https://mock.local/r09b',
        goal: 'Reach true ending.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          terminalPatterns: {
            win: ['TRUE_ENDING_REACHED'],
            loss: ['FATAL_BAD_END_SCREEN'],
          },
        },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
          checkpoint: { slots: 'unbounded' },
        },
        observe: async () => latestObsB,
        checkpoint: async (_label: string) => {
          savedSceneB = sceneB
          savedObsB = latestObsB
          return { slotId: 'cp-fork' }
        },
        restore: async (_slotId: string) => {
          sceneB = savedSceneB
          latestObsB = savedObsB
          return { observation: latestObsB }
        },
        executeAction: async ({ action }) => {
          if (action.op === 'click' && action.ref === 'e1') {
            // Even when Bad End happens in an already-visited ordinary room (`fork_hall`) WITH interactive buttons still visible,
            // `fork_hall` was NOT polluted into `knownSafeAnchorKeys` (`P1-10D`), so it properly classifies as `branch_bad_end` and restores!
            sceneB = 'fork_hall'
            latestObsB = makeObsB('fork_hall', 'FATAL_BAD_END_SCREEN', true)
            return {
              dispatched: true,
              actionSummary: 'click Drink Poison Chalice',
              afterObservation: latestObsB,
              evidenceRefs: ['tx-bad-end'],
            }
          }
          sceneB = 'golden_sanctuary'
          latestObsB = makeObsB('golden_sanctuary', 'TRUE_ENDING_REACHED', true)
          return {
            dispatched: true,
            actionSummary: 'click Open Golden Arch',
            afterObservation: latestObsB,
            evidenceRefs: ['tx-true-end'],
          }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          turnB += 1
          if (turnB === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'r09b-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'session.checkpoint',
                input: { slotId: 'cp-fork', label: 'Choice fork' },
                rationale: 'Checkpoint before choice.',
              }),
              latencyMs: 1,
            }
          }
          if (turnB === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'r09b-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e1' },
                goalStatus: 'in_progress',
                rationale: 'Test first option.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r09b-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e2' },
              goalStatus: 'in_progress',
              rationale: 'Pick alternate option after Bad End restore.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 4,
      runPolicy: createAutonomousCampaignRunPolicy(),
      tuning: { promptMode: 'v3.2' },
    })

    expect(resBadEnd.outcome).toBe('win')
    expect(resBadEnd.restoresUsed).toBe(1)
    expect(resBadEnd.steps).toBe(2)
    expect(resBadEnd.trace[0]?.canonicalProgress).toBe(false)
    expect(resBadEnd.metaBranchMemorySnapshot?.branchOutcomes.length).toBe(1)
    expect(resBadEnd.metaBranchMemorySnapshot?.deadEndSignatures.length).toBeGreaterThanOrEqual(1)
    expect(Object.keys(resBadEnd.campaignStateSnapshot?.ratchet.worldlineProgress ?? {})).toEqual([])
  })

  it('r10: completed_provisional, model self-claim, and unspecified-outcome isTerminal remain sticky clear_candidate across intermediate steps until authoritative clear_verified, and maxSteps slice exposes campaignContinuationState', async () => {
    let stepNum = 0
    let obsSeq = 0
    const makeR10Obs = (text: string, sceneStage = stepNum, changed = true): AtomicSurfaceObservation => ({
      observationId: `r10-obs-${++obsSeq}`,
      surfaceHash: changed ? `rev-r10-${obsSeq}` : 'rev-r10-same-scene',
      url: `https://mock.local/r10/stage-${sceneStage}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Turn Final Dial',
          disabled: false,
          bbox: { x: 120, y: 200, width: 160, height: 42 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Inspect Astrolabe',
          disabled: false,
          bbox: { x: 320, y: 200, width: 160, height: 42 },
        },
      ],
      layerV2: { sceneKey: `dial-stage-${sceneStage}`, perceptionTrace: [] },
      diffFromPrevious: makeUiDiff(changed),
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-r10-${obsSeq}`],
    })

    let latestR10Obs = makeR10Obs('Ring alignment stage 0', 0, true)
    const criticTriggersSeen: string[] = []
    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r10-prof',
        gameId: 'r10_provisional_gate',
        displayName: 'R10 Provisional Clear Candidate Gate',
        entryUrl: 'https://mock.local/r10',
        goal: 'Align all three astrolabe rings.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => latestR10Obs,
        executeAction: async () => {
          stepNum += 1
          // `M13-1-R4 P1-10B`: On intermediate Step 2, keep the EXACT SAME `sceneKey` (`dial-stage-1`),
          // ZERO terminal signal (`isTerminal: false`), and ZERO model self-claim (`in_progress`),
          // so Critic verification can ONLY fire via the dedicated `pending_clear_candidate` trigger!
          if (stepNum === 2) {
            latestR10Obs = makeR10Obs('Ring alignment stage 1 settling', 1, false)
          }
          else {
            const text = stepNum >= 4 ? 'ASTROLABE_WORLD_CLEAR_VERIFIED' : `Ring alignment stage ${stepNum}`
            latestR10Obs = makeR10Obs(text, stepNum, true)
          }
          return {
            dispatched: true,
            actionSummary: 'click Turn Final Dial',
            afterObservation: latestR10Obs,
            evidenceRefs: [`tx-r10-${stepNum}`],
          }
        },
      },
      customEvaluator: (obs) => {
        if (obs.visibleTextBlocks.some(b => b.text.includes('ASTROLABE_WORLD_CLEAR_VERIFIED')))
          return { isTerminal: true, terminalOutcome: 'win' }
        // Step 3: `isTerminal: true` with `terminalOutcome: undefined` (`P0-04C`!)
        if (obs.visibleTextBlocks.some(b => b.text.includes('stage 3')))
          return { isTerminal: true }
        return { isTerminal: false }
      },
      modelAdapter: {
        invoke: async (inv) => {
          // Step 1 claims `achieved`; Steps 2..4 say `in_progress` to verify `pendingClearCandidate` stays sticky!
          const claimAchieved = inv.requestId.includes('step-1:')
          return {
            requestId: inv.requestId,
            adapterId: 'r10-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: claimAchieved ? 'achieved' : 'in_progress',
              rationale: claimAchieved ? 'Claim achieved early.' : 'Continue verifying rings.',
            }),
            latencyMs: 1,
          }
        },
      },
      criticAdapter: {
        metadata: {
          model: 'mock-provisional-critic',
          promptTemplateVersion: 'critic-goal-verifier.v2',
          provisionalCalibration: true,
        },
        verifyCompletion: async (req) => {
          criticTriggersSeen.push(req.trigger)
          return {
            verdict: 'achieved',
            evidence: 'Unverified provisional critic agreement',
            model: 'mock-provisional-critic',
            provisionalCalibration: true,
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 6,
      enableModelGoalCompletion: true,
      runPolicy: createAutonomousCampaignRunPolicy(),
      tuning: { promptMode: 'v3.2' },
    })

    // Step 1 set `pendingClearCandidate = true`; Step 2 (`in_progress`, NO scene change, NO terminal signal)
    // kept `clear_candidate` sticky & proactively re-queried critic via `trigger === 'pending_clear_candidate'` (`P1-10B`)!
    expect(res.steps).toBe(4)
    expect(res.outcome).toBe('win')
    expect(res.campaignOutcome).toBe('clear_verified')
    expect(res.criticCalls).toBeGreaterThanOrEqual(2)
    expect(criticTriggersSeen).toContain('pending_clear_candidate')

    // Verify `maxSteps` slice continuation (`P1-10C`): `slice1` saves a recovery checkpoint (`cp-slice1`), pauses at `maxSteps: 2`
    // with full `campaignContinuationState` (including `checkpoints`), and `slice2` passes `continuationState: slice1.campaignContinuationState`,
    // hits a `branch_bad_end` on `slice2` Step 1, auto-restores `cp-slice1` from `slice1`, and wins on `slice2` Step 2!
    let sliceStep = 0
    let latestSliceObs = makeR10Obs('Slice stage 0', 10, true)
    let savedSliceObs = latestSliceObs
    const sliceDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
        checkpoint: { slots: 'unbounded' },
      },
      observe: async () => latestSliceObs,
      checkpoint: async () => {
        savedSliceObs = latestSliceObs
        return { slotId: 'cp-slice1' }
      },
      restore: async () => {
        latestSliceObs = savedSliceObs
        return { observation: latestSliceObs }
      },
      executeAction: async ({ action }) => {
        sliceStep += 1
        if (action.op === 'click' && action.ref === 'e2') {
          latestSliceObs = makeR10Obs('SLICE2_BRANCH_BAD_END', 99, true)
        }
        else {
          latestSliceObs = makeR10Obs(sliceStep >= 4 ? 'ASTROLABE_WORLD_CLEAR_VERIFIED' : `Slice stage ${sliceStep}`, 10 + sliceStep, true)
        }
        return {
          dispatched: true,
          actionSummary: 'click Turn Final Dial',
          afterObservation: latestSliceObs,
          evidenceRefs: [`tx-slice-${sliceStep}`],
        }
      },
    }
    let slice1Turn = 0
    const slice1 = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r10-slice-prof',
        gameId: 'r10_slice_continuation',
        displayName: 'R10 Slice Continuation',
        entryUrl: 'https://mock.local/r10-slice',
        goal: 'Align rings across slices.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          terminalPatterns: {
            win: ['ASTROLABE_WORLD_CLEAR_VERIFIED'],
            loss: ['SLICE2_BRANCH_BAD_END'],
          },
        },
      },
      driver: sliceDriver,
      customEvaluator: (obs) => {
        if (obs.visibleTextBlocks.some(b => b.text.includes('ASTROLABE_WORLD_CLEAR_VERIFIED')))
          return { isTerminal: true, terminalOutcome: 'win' }
        if (obs.visibleTextBlocks.some(b => b.text.includes('SLICE2_BRANCH_BAD_END')))
          return { isTerminal: true, terminalOutcome: 'loss' }
        // Step 2: `isTerminal: true` with `terminalOutcome: undefined` (`P0-04C`!)
        if (obs.visibleTextBlocks.some(b => b.text.includes('Slice stage 2')))
          return { isTerminal: true }
        return { isTerminal: false }
      },
      modelAdapter: {
        invoke: async (inv) => {
          slice1Turn += 1
          if (slice1Turn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'r10-slice1-model',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'session.checkpoint',
                input: { slotId: 'cp-slice1', label: 'Saved in slice 1' },
                rationale: 'Save checkpoint in slice 1.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r10-slice1-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: inv.requestId.includes('step-1:') ? 'achieved' : 'in_progress',
              rationale: 'Advance slice 1.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      maxCampaignActions: 20,
      runPolicy: createAutonomousCampaignRunPolicy(),
      tuning: { promptMode: 'v3.2' },
    })
    expect(slice1.outcome).toBe('max_steps')
    expect(slice1.campaignOutcome).toBe('clear_candidate')
    expect(slice1.campaignStateSnapshot?.pendingClearCandidate).toBe(true)
    expect(slice1.campaignContinuationState?.resumable).toBe(true)
    expect(slice1.campaignContinuationState?.remainingCampaignActions).toBe(18)
    expect(slice1.campaignContinuationState?.checkpoints?.length).toBe(1)

    let slice2Turn = 0
    const slice2 = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r10-slice-prof',
        gameId: 'r10_slice_continuation',
        displayName: 'R10 Slice Continuation',
        entryUrl: 'https://mock.local/r10-slice',
        goal: 'Align rings across slices.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          terminalPatterns: {
            win: ['ASTROLABE_WORLD_CLEAR_VERIFIED'],
            loss: ['SLICE2_BRANCH_BAD_END'],
          },
        },
      },
      driver: sliceDriver,
      customEvaluator: (obs) => {
        if (obs.visibleTextBlocks.some(b => b.text.includes('ASTROLABE_WORLD_CLEAR_VERIFIED')))
          return { isTerminal: true, terminalOutcome: 'win' }
        if (obs.visibleTextBlocks.some(b => b.text.includes('SLICE2_BRANCH_BAD_END')))
          return { isTerminal: true, terminalOutcome: 'loss' }
        return { isTerminal: false }
      },
      modelAdapter: {
        invoke: async (inv) => {
          slice2Turn += 1
          return {
            requestId: inv.requestId,
            adapterId: 'r10-slice2-model',
            model: 'mock',
            output: JSON.stringify({
              mode: 'act',
              // Slice 2 Step 1 hits `e2` (`SLICE2_BRANCH_BAD_END`) -> auto-restores `cp-slice1` from Slice 1!
              action: { op: 'click', ref: slice2Turn === 1 ? 'e2' : 'e1' },
              goalStatus: 'in_progress',
              rationale: slice2Turn === 1 ? 'Trigger bad end in slice 2 to test cross-slice checkpoint restore.' : 'Win after restore.',
            }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      maxCampaignActions: 20,
      continuationState: slice1.campaignContinuationState,
      runPolicy: createAutonomousCampaignRunPolicy(),
      tuning: { promptMode: 'v3.2' },
    })
    expect(slice2.restoresUsed).toBe(1)
    expect(slice2.outcome).toBe('win')
    expect(slice2.campaignOutcome).toBe('clear_verified')
    expect(slice2.campaignBudgetSnapshot?.actionsSpent).toBe(4)
  })

  it('m13-1-r5-p2-02: closes all R01..R10 adversarial production counterexamples (compound any() pre-true rejection, prefix/title lead mismatch, 6-layer multi-bookmark & Planner sync, same-URL DOM pressed flip, auxiliary verify-H non-substitution, skill/optional micro-step defeat & unknown terminal credit block, and cross-slice proof/cooldown clocks)', async () => {
    // 1. R01 (`P0-01 A`): Live `any(A=true->true, B=false->true)` where `any` was ALREADY true before the action ->
    //    `0` objective completion and `0` `strongProof`!
    let r01AnySeq = 0
    let r01AnyAfter = false
    const makeR01AnyObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `r01-any-${++r01AnySeq}`,
      surfaceHash: `rev-r01-any-${r01AnyAfter ? 'after' : 'before'}`,
      url: 'https://mock.local/r01-any',
      visibleTextBlocks: [{
        region: 'main',
        text: r01AnyAfter ? 'LEAF_A_ALREADY_TRUE LEAF_B_NEWLY_TRUE' : 'LEAF_A_ALREADY_TRUE',
      }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Trigger B', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      diffFromPrevious: makeUiDiff(r01AnyAfter),
    })
    const r01AnyRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r01-any-prof',
        gameId: 'r01_any_already_true',
        displayName: 'R01 Compound Any Pre-True Guard',
        entryUrl: 'https://mock.local/r01-any',
        goal: 'Test compound any() pre-true guard.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'goal-compound-any',
          title: 'Compound Any Goal',
          advanceWhen: {
            kind: 'any',
            predicates: [
              { kind: 'text_matches', pattern: 'LEAF_A_ALREADY_TRUE' },
              { kind: 'text_matches', pattern: 'LEAF_B_NEWLY_TRUE' },
            ],
          },
          maxStepsBudget: 4,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeR01AnyObs(),
        executeAction: async () => {
          r01AnyAfter = true
          return { dispatched: true, actionSummary: 'click Trigger B', afterObservation: makeR01AnyObs(), evidenceRefs: ['ev-r01-any'] }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r01-any-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Trigger B.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(r01AnyRes.objectiveTreeSnapshot?.subgoals[0]?.status).toBe('active')
    expect(r01AnyRes.resolvedObjectiveIds ?? []).toEqual([])

    // 2. R02 (`P1-01`): Mutable `lead.title` coinciding with unrelated completed subgoal AND `scene_matches('vault')`
    //    landing on `'vault_annex'` while lead `targetSceneHint` is `'vault'` -> lead MUST NOT resolve!
    const vaultLead = {
      leadId: 'lead_inner_vault',
      kind: 'locked_obstacle' as const,
      title: 'vault_annex', // Mutable title deliberately spoofed to match `'vault_annex'`!
      evidenceQuote: 'Reach exact vault.',
      sourceSceneKey: 'foyer',
      targetSceneHint: 'vault',
      subjectId: 'entity_true_vault_door',
      status: 'active' as const,
      priority: 9,
      attempts: 0,
      createdAtStep: 1,
      updatedAtStep: 1,
      objectiveId: 'sub-vault-prefix',
    }
    const annexProof = evaluateSemanticPredicate(
      { kind: 'scene_matches', prefixOrExact: 'vault' },
      {
        observation: makeDummyObs({ layerV2: { sceneKey: 'vault_annex', perceptionTrace: [] } }),
        currentSceneKey: 'vault_annex',
        evalState: { isTerminal: false },
        consecutiveStableFrames: 1,
      },
      {
        observation: makeDummyObs({ layerV2: { sceneKey: 'foyer', perceptionTrace: [] } }),
        currentSceneKey: 'foyer',
        evalState: { isTerminal: false },
        consecutiveStableFrames: 0,
      },
    )
    expect(annexProof.satisfied).toBe(true)
    // Actual observed `subjectValue` is `'vault_annex'` (NOT requested prefix `'vault'`)!
    expect(annexProof.proof?.subjectValue).toBe('vault_annex')
    const completedAnnexSubgoal = {
      objectiveId: 'sub-vault-prefix',
      title: 'vault_annex',
      advanceWhen: { kind: 'scene_matches' as const, prefixOrExact: 'vault' },
      maxStepsBudget: 6,
      status: 'completed' as const,
      stepsSpent: 1,
      completionProof: annexProof.proof,
    }
    expect(canResolveLeadWithCertifiedSubgoal(vaultLead, completedAnnexSubgoal)).toBe(false)

    // 3. R03 (`P1-02`): 6-layer same-turn competition + multi-bookmark priority ordering (`suspendedLayer` > `originalPriority`)
    //    + Directed Planner replacement followed by preemption (zero Coordinator <-> ObjectiveTree split-brain!)
    let coordMulti = createCampaignCoordinatorState({
      campaignId: 'r03-6layer',
      rootIntent: 'Test 6-layer and multi-bookmark ordering',
      maxCampaignActions: 30,
    })
    // Same-turn 6-layer competition -> `terminal_recovery` (600) strictly beats `emergency_survival` (500), `locked_logistics` (400), `hypothesis_verification` (300), `standard_p0_p1_p2` (100)
    const sixLayerArb = arbitrateCampaignObjectives({
      state: coordMulti,
      candidates: [
        { layer: 'standard_p0_p1_p2', goalId: 'g-std', title: 'Std', reason: 'r', objectiveSpec: { objectiveId: 'g-std', title: 'Std', advanceWhen: { kind: 'canonical_progress' }, maxStepsBudget: 5 } },
        { layer: 'hypothesis_verification', goalId: 'g-hyp', title: 'Hyp', reason: 'r', objectiveSpec: { objectiveId: 'g-hyp', title: 'Hyp', advanceWhen: { kind: 'canonical_progress' }, maxStepsBudget: 5 } },
        { layer: 'locked_logistics', goalId: 'g-log', title: 'Log', reason: 'r', objectiveSpec: { objectiveId: 'g-log', title: 'Log', advanceWhen: { kind: 'canonical_progress' }, maxStepsBudget: 5 } },
        { layer: 'emergency_survival', goalId: 'g-surv', title: 'Surv', reason: 'r', objectiveSpec: { objectiveId: 'g-surv', title: 'Surv', advanceWhen: { kind: 'canonical_progress' }, maxStepsBudget: 5 } },
        { layer: 'terminal_recovery', goalId: 'g-term', title: 'Term', reason: 'r', objectiveSpec: { objectiveId: 'g-term', title: 'Term', advanceWhen: { kind: 'canonical_progress' }, maxStepsBudget: 5 } },
      ],
      currentFrontierFingerprint: 'hub',
      stepIndex: 1,
    })
    expect(sixLayerArb.activatedGoalId).toBe('g-term')

    // Multi-bookmark priority ordering: `bm-high-layer` (`suspendedLayer: 'locked_logistics'`) beats `bm-std-p10` (`standard_p0_p1_p2`, priority 10),
    // which in turn beats `bm-std-p4` (`standard_p0_p1_p2`, priority 4)!
    coordMulti = createCampaignCoordinatorState({ campaignId: 'r03-multibm', rootIntent: 'Multi BM', maxCampaignActions: 30 })
    for (const [gid, layer, prio] of [
      ['g-p4', 'standard_p0_p1_p2', 4],
      ['g-p10', 'standard_p0_p1_p2', 10],
      ['g-log-suspended', 'locked_logistics', 2],
    ] as const) {
      coordMulti.goals[gid] = {
        goalId: gid,
        level: 'tactical',
        title: gid,
        status: 'suspended',
        originalPriority: prio,
        frontierFingerprint: 'hub',
        resumePredicates: [],
        prerequisiteGoalIds: [],
        successSignals: [],
        falsificationSignals: [],
        evidenceRefs: [],
        activeStepsSpent: 1,
        lastVerifiedProgressStep: 1,
      }
      coordMulti.bookmarks.push({
        bookmarkId: `bm:${gid}`,
        campaignId: 'r03-multibm',
        timelineEpoch: 0,
        parentGoalId: 'root',
        suspendedObjectiveId: gid,
        suspendedLayer: layer,
        preemptingObjectiveId: 'preemptor-done',
        preemptingInstanceId: 'pinst:preemptor-done:1',
        linkedLeadIds: [],
        originalPriority: prio,
        frontierFingerprint: 'hub',
        resumePredicates: [],
        remainingActiveBudget: 5,
        progressEvidenceRefs: [],
        suspendedAtStep: 1,
        reason: 'preempted',
      })
    }
    const multiBmWinner1 = arbitrateCampaignObjectives({
      state: coordMulti,
      candidates: [
        { layer: 'resume_bookmark', goalId: 'g-p4', title: 'g-p4', reason: 'r', originalPriority: 4, objectiveSpec: { objectiveId: 'g-p4', title: 'g-p4', advanceWhen: { kind: 'canonical_progress' }, maxStepsBudget: 5 } },
        { layer: 'resume_bookmark', goalId: 'g-p10', title: 'g-p10', reason: 'r', originalPriority: 10, objectiveSpec: { objectiveId: 'g-p10', title: 'g-p10', advanceWhen: { kind: 'canonical_progress' }, maxStepsBudget: 5 } },
        { layer: 'resume_bookmark', goalId: 'g-log-suspended', title: 'g-log-suspended', reason: 'r', originalPriority: 2, objectiveSpec: { objectiveId: 'g-log-suspended', title: 'g-log-suspended', advanceWhen: { kind: 'canonical_progress' }, maxStepsBudget: 5 } },
      ],
      currentFrontierFingerprint: 'hub',
      verifiedPreemptorGoalIds: new Set(['preemptor-done']),
      verifiedPreemptorInstanceIds: new Set(['pinst:preemptor-done:1']),
      stepIndex: 2,
    })
    expect(multiBmWinner1.activatedGoalId).toBe('g-log-suspended')

    // Directed Planner replaces `plan-old-A` with `plan-new-B` on Step 1, then survival preempts on Step 2 ->
    // Coordinator bookmark MUST record `suspendedObjectiveId === 'plan-new-B'` (never stale `'plan-old-A'`)!
    let planSyncStep = 0
    let planSyncLowHp = false
    const makePlanSyncObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `ps-${++planSyncStep}`,
      surfaceHash: `rev-ps-${planSyncStep}`,
      url: 'https://mock.local/plan-sync',
      visibleTextBlocks: [{ region: 'main', text: `Plan sync ${planSyncStep}` }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Advance', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      ...(planSyncLowHp ? { layerV2: { semantic: { 'entity:hero_unit.hpRatio': 0.1 } } } : {}),
      diffFromPrevious: makeUiDiff(true),
    })
    const planSyncRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r03-plan-sync',
        gameId: 'r03_planner_preempt_sync',
        displayName: 'R03 Planner Preemption Sync',
        entryUrl: 'https://mock.local/plan-sync',
        goal: 'Reach citadel.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'plan-old-A',
          title: 'Old Goal A',
          advanceWhen: { kind: 'text_matches', pattern: 'CITADEL_REACHED' },
          maxStepsBudget: 1, // expires on Step 1 Stage 2 so Planner immediately installs `plan-new-B`!
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makePlanSyncObs(),
        executeAction: async () => {
          planSyncLowHp = true
          return { dispatched: true, actionSummary: 'click Advance', afterObservation: makePlanSyncObs(), evidenceRefs: ['ev-ps'] }
        },
      },
      initialObjectiveTree: {
        rootGoal: 'Reach citadel.',
        revision: 1,
        subgoals: [{
          objectiveId: 'plan-old-A',
          title: 'Old Goal A',
          advanceWhen: { kind: 'text_matches', pattern: 'CITADEL_REACHED' },
          maxStepsBudget: 1,
          status: 'active',
          stepsSpent: 1,
        }],
      },
      plannerAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'ps-planner',
          model: 'mock-planner',
          output: JSON.stringify({
            subgoals: [{
              objectiveId: 'plan-new-B',
              title: 'New Planner Goal B',
              advanceWhen: { kind: 'text_matches', pattern: 'CITADEL_REACHED' },
              maxStepsBudget: 8,
            }],
          }),
          latencyMs: 1,
        }),
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'ps-exec',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Step.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(planSyncRes.campaignStateSnapshot?.bookmarks[0]?.suspendedObjectiveId).toBe('plan-new-B')
    expect(planSyncRes.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId === 'plan-new-B')?.status).toBe('suspended')

    // 4. R07 (`P1-04` & `P1-07`): Same-URL ordinary button `pressed: false -> true` + label change creates ZERO cross-scene
    //    `StateGraph` outgoingEdges and ZERO `ProgressLease` renewal; plus strict entity ID token order/suffix checks!
    let pressedState = false
    let r07BtnSeq = 0
    const makeSameUrlBtnObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `r07-btn-${++r07BtnSeq}`,
      surfaceHash: `rev-r07-btn-${pressedState ? 'on' : 'off'}-${r07BtnSeq}`,
      url: 'https://mock.local/same-room',
      visibleTextBlocks: [{ region: 'main', text: pressedState ? 'Shield is ON' : 'Shield is OFF' }],
      elements: [{
        ref: 'e1',
        source: 'dom',
        role: 'button',
        tag: 'button',
        name: pressedState ? 'Shield Active' : 'Activate Shield',
        pressed: pressedState,
        disabled: false,
        bbox: { x: 40, y: 80, width: 140, height: 40 },
      }],
      diffFromPrevious: makeUiDiff(r07BtnSeq > 1),
    })
    const sameUrlBtnRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r07-same-url-btn',
        gameId: 'r07_same_url_button_flip',
        displayName: 'R07 Same URL Button Pressed Flip',
        entryUrl: 'https://mock.local/same-room',
        goal: 'Reach distant vault.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'nav-vault',
          title: 'Navigate to Distant Vault',
          targetSceneKey: 'distant_vault',
          advanceWhen: { kind: 'scene_matches', prefixOrExact: 'distant_vault' },
          maxStepsBudget: 6,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeSameUrlBtnObs(),
        executeAction: async () => {
          pressedState = !pressedState
          return { dispatched: true, actionSummary: 'click Toggle Shield', afterObservation: makeSameUrlBtnObs(), evidenceRefs: ['ev-btn'] }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r07-btn-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Flip button.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const allCrossSceneEdges = Object.values(sameUrlBtnRes.stateGraphSnapshot?.nodes ?? {})
      .flatMap(node => Object.values(node.transitions).flatMap(byTo => Object.keys(byTo).filter(toKey => toKey !== node.sceneKey)))
    expect(allCrossSceneEdges).toEqual([])
    expect(sameUrlBtnRes.objectiveTreeSnapshot?.subgoals[0]?.stepsSinceLastRenewal).toBe(2)

    // Strict entity ID token ordering / numbering / mixed-script suffix isolation (`P1-07`)
    let strictEnt = createGenericEntityTable()
    strictEnt = upsertEntityRecord(strictEnt, { entityKey: 'red_key_2', kind: 'item', label: 'red_key_2', attrs: { held: true }, stepIndex: 1 })
    strictEnt = upsertEntityRecord(strictEnt, { entityKey: 'key_red', kind: 'item', label: 'key_red', attrs: { held: true }, stepIndex: 1 })
    strictEnt = upsertEntityRecord(strictEnt, { entityKey: 'red_key_碎片', kind: 'item', label: 'red_key_碎片', attrs: { held: true }, stepIndex: 1 })
    expect(computePrerequisiteStateVersion(strictEnt, ['red_key_1'])).toBe(DEFAULT_PREREQ_STATE_VERSION)
    expect(computePrerequisiteStateVersion(strictEnt, ['red_key'])).toBe(DEFAULT_PREREQ_STATE_VERSION)

    // Multi-NPC subject-grouped dialogue options (`extractObservedOptionsBySubject`, `P1-07`)
    const groupedOpts = extractObservedOptionsBySubject(makeDummyObs({
      hasActiveDialog: true,
      elements: [
        { ref: 'e1', source: 'dom', role: 'option', tag: 'button', name: 'Buy Potion', entityId: 'npc_merchant', inDialog: true, disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'option', tag: 'button', name: 'Unattributed Choice', inDialog: true, disabled: false, bbox: { x: 10, y: 50, width: 80, height: 30 } },
      ],
    }))
    expect(groupedOpts.npc_merchant).toEqual(['Buy Potion'])
    expect(groupedOpts.npc_guard).toBeUndefined()

    // 5. R08 (`P0-02 A` & `P0-03 A/B`): Auxiliary `verify-H` completing strongly while original `blockedGoalId` `G` remains
    //    `suspended` issues ZERO `KnowledgeVerificationProof`s! Plus skill behavior change resets `stats.successes` to 0!
    let r08AuxTurn = 0
    let r08AuxExecCount = 0
    let r08AuxVerified = false
    const makeR08AuxObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `r08-aux-${r08AuxTurn}-${r08AuxExecCount}`,
      surfaceHash: `rev-r08-aux-${r08AuxVerified ? 'aux' : 'init'}-${r08AuxTurn}-${r08AuxExecCount}`,
      url: 'https://mock.local/r08-aux',
      visibleTextBlocks: [{ region: 'main', text: r08AuxVerified ? 'AUX_LEVER_CLICKED_ONLY' : 'MAIN_GATE_STILL_SEALED' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Test Aux Lever', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      diffFromPrevious: makeUiDiff(r08AuxVerified),
    })
    const r08AuxRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r08-aux-prof',
        gameId: 'r08_aux_verify_non_substitution',
        displayName: 'R08 Verify-H Non-Substitution',
        entryUrl: 'https://mock.local/r08-aux',
        goal: 'Open main gate.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'goal-main-gate-G',
          title: 'Open Main Gate G',
          advanceWhen: { kind: 'text_matches', pattern: 'MAIN_GATE_TRULY_OPENED' },
          maxStepsBudget: 8,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeR08AuxObs(),
        executeAction: async () => {
          r08AuxExecCount += 1
          if (r08AuxExecCount >= 2)
            r08AuxVerified = true
          return { dispatched: true, actionSummary: 'click Test Aux Lever', afterObservation: makeR08AuxObs(), evidenceRefs: ['ev-aux'] }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{
          hypothesisId: 'hyp-aux-only',
          blockedGoalId: 'goal-main-gate-G',
          targetPredicate: { kind: 'text_matches', pattern: 'AUX_LEVER_CLICKED_ONLY' },
        }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          r08AuxTurn += 1
          if (r08AuxTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'r08-aux-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: {}, rationale: 'Stage H.' }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r08-aux-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Complete verify-H while G stays suspended.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
      tuning: { promptMode: 'v3.2' },
    })
    // `verify-H` completed strongly on Step 2 while `goal-main-gate-G` remained suspended -> ZERO proofs issued!
    const r08VerifySub = r08AuxRes.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId.startsWith('verify-'))
    const r08GateGSub = r08AuxRes.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'goal-main-gate-G')
    expect(r08VerifySub?.status).toBe('completed')
    expect(r08VerifySub?.completionProof?.strongProof).toBe(true)
    expect(r08GateGSub?.status).toBe('suspended')
    expect(Object.keys(r08AuxRes.verificationProofs ?? {})).toEqual([])
    expect(r08AuxRes.resolvedObjectiveIds ?? []).toEqual([])

    // Skill semantic behavior change (`autoTrigger` / `interruptOn` / `maxMicroSteps`) resets `stats.successes` (`P0-03 B`)!
    let skillReg = createSkillRegistry([{
      skillId: 's-reset',
      name: 'Skill Reset Check',
      description: 'desc',
      precondition: { kind: 'text_matches', pattern: 'Ready' },
      steps: [{ op: 'press_key', key: 'a' }],
      termination: { kind: 'no_active_dialog' },
      autoTrigger: false,
    }])
    skillReg = recordSkillOutcome(skillReg, 's-reset', true, 'completed')
    skillReg = recordSkillOutcome(skillReg, 's-reset', true, 'completed')
    expect(skillReg.skills['s-reset']?.stats.successes).toBe(2)
    skillReg = upsertSkillSpec(skillReg, {
      ...skillReg.skills['s-reset']!.spec,
      autoTrigger: true,
    }, 10)
    expect(skillReg.skills['s-reset']?.stats.successes).toBe(0)

    // 6. R09 (`P0-04 A/B/C`):
    //    (a) Closed-loop SKILL optional undispatched micro-step (`dispatched: false, optional: true`) returning a transient defeat frame,
    //        followed by a final victory-looking frame in NON-CAMPAIGN mode -> `outcome === 'loss'` & `skill.stats.successes === 0`!
    let r09SkillCall = 0
    let r09SkillObs = makeDummyObs({
      observationId: 'r09-sk-0',
      surfaceHash: 'rev-r09-sk-0',
      url: 'https://mock.local/r09-skill',
      visibleTextBlocks: [{ region: 'main', text: 'SKILL_READY_PROMPT' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Engage', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
    })
    const r09SkillLossRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09-skill-micro-loss',
        gameId: 'r09_noncampaign_skill_micro_loss',
        displayName: 'R09 Skill Optional Micro-Step Defeat',
        entryUrl: 'https://mock.local/r09-skill',
        goal: 'Survive encounter.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          terminalPatterns: {
            win: ['FAKE_POST_WIPE_VICTORY_BANNER'],
            loss: ['TRANSIENT_OPTIONAL_STEP_WIPEOUT'],
          },
        },
        initialSkills: [{
          skillId: 'auto-engage-skill',
          name: 'Auto Engage Skill',
          description: '2-step skill with optional first micro-step',
          precondition: { kind: 'text_matches', pattern: 'SKILL_READY_PROMPT' },
          steps: [
            { op: 'click', nameIncludes: 'Engage', optional: true },
            { op: 'click', nameIncludes: 'Engage' },
          ],
          termination: { kind: 'text_matches', pattern: 'FAKE_POST_WIPE_VICTORY_BANNER' },
          autoTrigger: true,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => r09SkillObs,
        executeAction: async () => {
          r09SkillCall += 1
          if (r09SkillCall === 1) {
            // Optional micro-step 1 fails dispatch (`dispatched: false`) while returning transient wipeout frame!
            const wipeObs = makeDummyObs({
              observationId: 'r09-sk-wipe',
              surfaceHash: 'rev-r09-sk-wipe',
              url: 'https://mock.local/r09-skill',
              visibleTextBlocks: [{ region: 'main', text: 'TRANSIENT_OPTIONAL_STEP_WIPEOUT' }],
              elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Engage', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
              diffFromPrevious: makeUiDiff(true),
            })
            return { dispatched: false, actionSummary: 'optional failed step', afterObservation: wipeObs, evidenceRefs: ['ev-wipe'] }
          }
          r09SkillObs = makeDummyObs({
            observationId: 'r09-sk-end',
            surfaceHash: 'rev-r09-sk-end',
            url: 'https://mock.local/r09-skill',
            visibleTextBlocks: [{ region: 'main', text: 'FAKE_POST_WIPE_VICTORY_BANNER' }],
            elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Engage', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
            diffFromPrevious: makeUiDiff(true),
          })
          return { dispatched: true, actionSummary: 'step 2', afterObservation: r09SkillObs, evidenceRefs: ['ev-end'] }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: false,
      runPolicy: { crossEpisodeMemory: 'read_write' },
      tuning: { promptMode: 'v3.2' },
    })
    expect(r09SkillLossRes.outcome).toBe('loss')
    expect(r09SkillLossRes.skillRegistrySnapshot?.skills['auto-engage-skill']?.stats.successes).toBe(0)

    //    (b) Non-campaign custom-evaluator unknown terminal (`isTerminal: true, terminalOutcome: undefined`, `physicalUiChanged: false`)
    //        -> `verifiedProgress === false`, `0` macro/skill credit, `outcome === 'completed_provisional'`!
    const unkObs = makeDummyObs({
      observationId: 'r09-unk-0',
      surfaceHash: 'rev-r09-unk-static',
      url: 'https://mock.local/r09-unk',
      visibleTextBlocks: [{ region: 'main', text: 'Ambiguous End Screen' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Continue', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      diffFromPrevious: makeUiDiff(false),
    })
    const unkLedger = createGenericMemoryLedger()
    unkLedger.macros['m-unk'] = {
      macroId: 'm-unk',
      name: 'Macro Unknown Terminal',
      description: 'desc',
      steps: [{ op: 'click', nameIncludes: 'Continue' }],
      learnedAt: '2026-12-14T00:00:00.000Z',
      usageCount: 0,
      verifiedCount: 0,
    }
    let unkActionDispatched = false
    const r09UnkRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09-unk-prof',
        gameId: 'r09_noncampaign_unknown_terminal',
        displayName: 'R09 Unknown Terminal No Credit',
        entryUrl: 'https://mock.local/r09-unk',
        goal: 'Finish cleanly.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => unkObs,
        executeAction: async () => {
          unkActionDispatched = true
          return { dispatched: true, actionSummary: 'click Continue', afterObservation: unkObs, evidenceRefs: ['ev-unk'] }
        },
      },
      customEvaluator: () => (unkActionDispatched ? { isTerminal: true } : { isTerminal: false }),
      initialMemoryLedger: unkLedger,
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r09-unk-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'run_macro', macroId: 'm-unk', goalStatus: 'in_progress', rationale: 'Run macro.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: false,
      tuning: { promptMode: 'v3.2' },
    })
    expect(r09UnkRes.outcome).toBe('completed_provisional')
    expect(r09UnkRes.trace[0]?.uiChanged).toBe(false)
    expect(r09UnkRes.trace[0]?.canonicalProgress).toBe(false)
    expect(r09UnkRes.memoryLedgerSnapshot?.macros['m-unk']?.verifiedCount).toBe(0)

    // 7. R10 (`P1-10 B` & `P1-10 C`):
    //    (a) `enableModelGoalCompletion: false` while model continuously claims `goalStatus: 'achieved'` after `pendingClearCandidate`
    //        -> independent `'pending_clear_candidate'` Critic follow-up STILL executes and verifies clear!
    let r10NoModelCompStep = 0
    const makeR10ClearObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `r10-nmc-${++r10NoModelCompStep}`,
      surfaceHash: `rev-r10-nmc-${r10NoModelCompStep}`,
      url: 'https://mock.local/r10-nmc',
      visibleTextBlocks: [{ region: 'main', text: 'PROVISIONAL_ENDING_BANNER' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Next', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      screenshotBase64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
      diffFromPrevious: makeUiDiff(true),
    })
    let r10ActionCount = 0
    const r10NoModelCompRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r10-nmc-prof',
        gameId: 'r10_pending_clear_model_comp_off',
        displayName: 'R10 Pending Clear Independent Critic',
        entryUrl: 'https://mock.local/r10-nmc',
        goal: 'Verify ending.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeR10ClearObs(),
        executeAction: async () => {
          r10ActionCount += 1
          return { dispatched: true, actionSummary: 'click Next', afterObservation: makeR10ClearObs(), evidenceRefs: ['ev-nmc'] }
        },
      },
      // Step 1 post-action triggers provisional unknown terminal (`clear_candidate`), Step 2 requires independent Critic verification!
      customEvaluator: () => (r10ActionCount === 1 ? { isTerminal: true } : { isTerminal: false }),
      enableModelGoalCompletion: false,
      criticAdapter: {
        metadata: { model: 'mock-critic', promptTemplateVersion: 'critic-v1' },
        verifyCompletion: async () => ({
          verdict: 'achieved',
          evidence: 'Verified clear independently of model self-claim.',
          model: 'mock-critic',
          latencyMs: 1,
        }),
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r10-nmc-m',
          model: 'mock',
          // Model continuously self-claims `achieved` on EVERY step while `enableModelGoalCompletion === false`!
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'achieved', rationale: 'Keep claiming achieved.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      runPolicy: createAutonomousCampaignRunPolicy(),
      tuning: { promptMode: 'v3.2' },
    })
    expect(r10NoModelCompRes.criticCalls).toBe(1)
    expect(r10NoModelCompRes.outcome).toBe('completed')
    expect(r10NoModelCompRes.campaignOutcome).toBe('clear_verified')

    //    (b) Cross-slice (`sliceA -> sliceB`) monotonic `campaignStepOffset` preserves Slice B pre-checkpoint proof (`verifiedAtStep = 4` vs `savedAtStep = 5`)
    //        across a Step 5 Bad-End restore, proves two-step `verify-H -> resume G -> mint proof` (`P0-02 A`), AND enforces `escalationCooldownSteps` across slices!
    let csSeq = 0
    let csPhase: 'sealed' | 'keystone_loosened' | 'arch_opened' | 'bad_end' = 'sealed'
    const makeCrossSliceProofObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `cs-obs-${++csSeq}`,
      surfaceHash: `rev-cs-${csPhase}-${csSeq}`,
      url: 'https://mock.local/cs-proof',
      visibleTextBlocks: [{
        region: 'main',
        text: csPhase === 'bad_end'
          ? 'CS_BRANCH_BAD_END'
          : (csPhase === 'arch_opened'
              ? 'CS_STONE_ARCH_OPENED'
              : (csPhase === 'keystone_loosened' ? 'CS_AUX_KEYSTONE_LOOSENED' : 'CS_STONE_ARCH_SEALED')),
      }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Push Arch', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Trigger Bad End', disabled: false, bbox: { x: 180, y: 20, width: 120, height: 36 } },
      ],
      diffFromPrevious: makeUiDiff(csPhase !== 'sealed'),
    })
    let csLatest = makeCrossSliceProofObs()
    let csSavedPhase: 'sealed' | 'keystone_loosened' | 'arch_opened' | 'bad_end' = 'sealed'
    let sliceBCommitCount = 0
    const csPolicy = createAutonomousCampaignRunPolicy({
      epistemic: {
        mode: 'proactive',
        capabilities: ['epistemic.search'],
        maxRequestsPerCampaign: 4,
        escalationCooldownSteps: 4,
        persistVerifiedKnowledge: true,
      },
    })
    const csDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
        checkpoint: { slots: 'unbounded' },
      },
      observe: async () => csLatest,
      checkpoint: async () => {
        csSavedPhase = csPhase
        return { slotId: 'cp-post-proof' }
      },
      restore: async () => {
        csPhase = csSavedPhase
        csLatest = makeCrossSliceProofObs()
        return { observation: csLatest }
      },
      executeAction: async ({ action }) => {
        if (action.op === 'click' && action.ref === 'e2') {
          csPhase = 'bad_end'
        }
        else if (sliceBCommitCount === 1) {
          csPhase = 'keystone_loosened'
        }
        else if (sliceBCommitCount >= 2) {
          csPhase = 'arch_opened'
        }
        csLatest = makeCrossSliceProofObs()
        return { dispatched: true, actionSummary: 'act', afterObservation: csLatest, evidenceRefs: [`ev-cs-${csSeq}`] }
      },
    }
    let sliceATurn = 0
    const sliceA = await runAtomicGameAgentSession({
      profile: {
        profileId: 'cs-proof-prof',
        gameId: 'r10_cross_slice_proof_clock',
        displayName: 'R10 Cross Slice Proof Clock',
        entryUrl: 'https://mock.local/cs-proof',
        goal: 'Open stone arch.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { loss: ['CS_BRANCH_BAD_END'] } },
        initialSubgoals: [{
          objectiveId: 'cs-open-arch',
          title: 'Open Stone Arch',
          advanceWhen: { kind: 'text_matches', pattern: 'CS_STONE_ARCH_OPENED' },
          maxStepsBudget: 10,
        }],
      },
      driver: csDriver,
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{
          hypothesisId: 'hyp-cs-arch',
          blockedGoalId: 'cs-open-arch',
          targetPredicate: { kind: 'text_matches', pattern: 'CS_AUX_KEYSTONE_LOOSENED' },
        }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          sliceATurn += 1
          // Slice A Step 2 (`cStep = 2`) dispatches external research (`lastExternalResearchStep = 2`)!
          if (sliceATurn === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'cs-a',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: {}, rationale: 'Research at step 2.' }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'cs-a',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Hold.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      maxCampaignActions: 20,
      runPolicy: csPolicy,
      tuning: { promptMode: 'v3.2' },
    })
    expect(sliceA.campaignContinuationState?.campaignStepOffset).toBe(2)
    expect(sliceA.campaignContinuationState?.lastExternalResearchStep).toBe(2)

    let sliceBTurn = 0
    const sliceBRawTurns: AtomicRawTurnRecord[] = []
    const sliceB = await runAtomicGameAgentSession({
      profile: {
        profileId: 'cs-proof-prof',
        gameId: 'r10_cross_slice_proof_clock',
        displayName: 'R10 Cross Slice Proof Clock',
        entryUrl: 'https://mock.local/cs-proof',
        goal: 'Open stone arch.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { loss: ['CS_BRANCH_BAD_END'] } },
      },
      driver: csDriver,
      continuationState: sliceA.campaignContinuationState,
      dumpTrainingTrace: true,
      onRawTurn: (t) => {
        sliceBRawTurns.push(t)
      },
      modelAdapter: {
        invoke: async (inv) => {
          sliceBTurn += 1
          // Slice B Step 1 Turn 1 (`cStep = 3`, `3 - 2 = 1 < cooldown 4`): research attempt MUST hit `cooldown_active`!
          if (sliceBTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'cs-b',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: {}, rationale: 'Test cross-slice cooldown.' }),
              latencyMs: 1,
            }
          }
          // Slice B Step 1 Turn 2 (`cStep = 3`): completes auxiliary `verify-H` (`CS_AUX_KEYSTONE_LOOSENED`)!
          if (sliceBTurn === 2) {
            sliceBCommitCount = 1
            return {
              requestId: inv.requestId,
              adapterId: 'cs-b',
              model: 'mock',
              output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Verify keystone at cStep 3.' }),
              latencyMs: 1,
            }
          }
          // Slice B Step 2 (`cStep = 4`): `cs-open-arch` resumed from bookmark -> opens arch & mints proof at monotonic `verifiedAtStep = 4`!
          if (sliceBTurn === 3) {
            sliceBCommitCount = 2
            return {
              requestId: inv.requestId,
              adapterId: 'cs-b',
              model: 'mock',
              output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Open arch at cStep 4.' }),
              latencyMs: 1,
            }
          }
          // Slice B Step 3 Turn 1 (`cStep = 5`): saves checkpoint AFTER proof was minted (`savedAtStep = 5 > verifiedAtStep = 4`)!
          if (sliceBTurn === 4) {
            return {
              requestId: inv.requestId,
              adapterId: 'cs-b',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { slotId: 'cp-post-proof', label: 'After proof' }, rationale: 'Save after proof.' }),
              latencyMs: 1,
            }
          }
          // Slice B Step 3 Turn 2 (`cStep = 5`): triggers Bad-End -> auto-restores `cp-post-proof`!
          return {
            requestId: inv.requestId,
            adapterId: 'cs-b',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Trigger bad end after post-proof checkpoint.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      maxCampaignActions: 20,
      runPolicy: csPolicy,
      tuning: { promptMode: 'v3.2' },
    })
    expect(sliceBRawTurns[0]?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"cooldown_active"')
    expect(sliceB.campaignBudgetSnapshot?.externalRequestsSpent).toBe(1) // skipped cooldown request did NOT charge budget!
    expect(sliceB.restoresUsed).toBe(1)
    expect(sliceB.assistedByRestore).toBe(true)
    const csProofs = Object.values(sliceB.verificationProofs ?? {})
    expect(csProofs.length).toBe(1)
    expect(csProofs[0]?.blockedGoalId).toBe('cs-open-arch')
    expect(csProofs[0]?.verifiedAtStep).toBe(4)
    expect(csProofs[0]?.timelineId).toBe(sliceA.sessionId)
    expect(sliceB.trustedRequestIds ?? []).toContain(csProofs[0]?.requestId)
    // Proof minted at `cStep = 4` BEFORE checkpoint at `cStep = 5` was NOT falsely revoked by local slice step numbering!
    expect(sliceB.revokedProofIds ?? []).toEqual([])
  })

  it('m13-1-r7 r01: enforces tri-state strong predicate transitions (missing attr, stale eq, cross-scene, legacy bag, missing score baseline) and blocks unbound-objective score R3', async () => {
    // =========================================================================
    // 1. R01 (`P0-01 ① & ②`):
    //    (a) Missing `beforeContext` / `beforeEvalCtx` NEVER yields `strongProof: true` or completes an objective;
    //    (b) Stale historical `worldObservedAttrs` cache from an earlier step/scene is REJECTED on `entity_attr_increased`,
    //        whereas freshly observed same-step pre/post values SUCCEED (`strongProof: true`);
    //    (c) Reflection applied with NO active objective (`activeObjectiveIdAtApply === undefined`) followed by a genuine
    //        new landmark or curated narrative beat emits AT MOST `R2` (`0` `R3`!), whereas bound strong completion earns `R3`!
    // =========================================================================
    const staticTextRes = evaluateSemanticPredicate(
      { kind: 'text_matches', pattern: 'VAULT_OPEN' },
      { observation: makeDummyObs({ visibleTextBlocks: [{ region: 'main', text: 'VAULT_OPEN' }] }) },
    )
    expect(staticTextRes.satisfied).toBe(true)
    expect(staticTextRes.proof?.newlySatisfied).toBe(false)
    expect(staticTextRes.proof?.strongProof).toBe(false)

    let freshTableBefore = createGenericEntityTable()
    freshTableBefore = upsertEntityRecord(freshTableBefore, {
      entityKey: 'altar_charge',
      kind: 'generic',
      label: 'Altar Charge',
      attributeOrigin: 'world_observed',
      observedPhase: 'before',
      sceneKey: 'shrine_east',
      attrs: { power: 2 },
      stepIndex: 5,
    })
    const freshTableAfter = upsertEntityRecord(freshTableBefore, {
      entityKey: 'altar_charge',
      kind: 'generic',
      label: 'Altar Charge',
      attributeOrigin: 'world_observed',
      observedPhase: 'after',
      sceneKey: 'shrine_east',
      attrs: { power: 6 },
      stepIndex: 5,
    })
    // Missing `beforeContext` on `entity_attr_increased` -> REJECTED!
    const noBeforeInc = evaluateSemanticPredicate(
      { kind: 'entity_attr_increased', entityKey: 'altar_charge', attr: 'power', baselineValue: 2, minDelta: 3 },
      { observation: makeDummyObs(), currentSceneKey: 'shrine_east', currentStepIndex: 5, entityTable: freshTableAfter },
    )
    expect(noBeforeInc.satisfied).toBe(false)

    // Stale historical pre-value from step 1 in `'shrine_west'` (unrefreshed at step 5 in `'shrine_east'`) -> REJECTED!
    let staleTableBefore = createGenericEntityTable()
    staleTableBefore = upsertEntityRecord(staleTableBefore, {
      entityKey: 'altar_charge',
      kind: 'generic',
      label: 'Altar Charge',
      attributeOrigin: 'world_observed',
      observedPhase: 'before',
      sceneKey: 'shrine_west',
      attrs: { power: 2 },
      stepIndex: 1,
    })
    const staleBeforeInc = evaluateSemanticPredicate(
      { kind: 'entity_attr_increased', entityKey: 'altar_charge', attr: 'power', baselineValue: 2, minDelta: 3 },
      { observation: makeDummyObs(), currentSceneKey: 'shrine_east', currentStepIndex: 5, entityTable: freshTableAfter },
      { observation: makeDummyObs(), currentSceneKey: 'shrine_east', currentStepIndex: 5, entityTable: staleTableBefore },
    )
    expect(staleBeforeInc.satisfied).toBe(false)

    // Positive control: fresh step-5 pre/post world-observed increase in `'shrine_east'` -> SUCCEEDS with `strongProof: true`!
    const freshInc = evaluateSemanticPredicate(
      { kind: 'entity_attr_increased', entityKey: 'altar_charge', attr: 'power', baselineValue: 2, minDelta: 3 },
      { observation: makeDummyObs(), currentSceneKey: 'shrine_east', currentStepIndex: 5, entityTable: freshTableAfter },
      { observation: makeDummyObs(), currentSceneKey: 'shrine_east', currentStepIndex: 5, entityTable: freshTableBefore },
    )
    expect(freshInc.satisfied).toBe(true)
    expect(freshInc.proof?.strongProof).toBe(true)

    // `advanceObjectiveTreeOnStep` without `beforeEvalCtx` refuses completion!
    const treeNoBefore = createObjectiveTreeState({
      rootGoal: 'Unlock',
      initialSubgoals: [{ objectiveId: 'sub-nb', title: 'Unlock', advanceWhen: { kind: 'text_matches', pattern: 'VAULT_OPEN' }, maxStepsBudget: 5 }],
    })
    const advNoBefore = advanceObjectiveTreeOnStep(
      treeNoBefore,
      { observation: makeDummyObs({ visibleTextBlocks: [{ region: 'main', text: 'VAULT_OPEN' }] }) },
      1,
    )
    expect(advNoBefore.advancedObjectiveIds).toEqual([])
    expect(advNoBefore.tree.subgoals[0]?.status).toBe('active')

    // Unbound landmark / narrative beat when `activeObjectiveIdAtApply === undefined` caps at `R2`, NEVER `R3`!
    const unboundOriginObs = makeDummyObs({
      observationId: 'ub-b',
      surfaceHash: 'rev-ub-b',
      url: 'https://mock.local/hub-origin',
      frameMetrics: { meanLuminance: 120, isDarkFrame: false, perceptualHash: '1111111100000000' },
      visibleTextBlocks: [{ region: 'main', text: 'Main Crossroads Lobby' }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Side Hall', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Locked Vault', disabled: false, bbox: { x: 120, y: 10, width: 100, height: 30 } },
      ],
    })
    const unboundBranchBObs = makeDummyObs({
      observationId: 'ub-a1',
      surfaceHash: 'rev-ub-a1',
      url: 'https://mock.local/side-hallway',
      frameMetrics: { meanLuminance: 125, isDarkFrame: false, perceptualHash: 'aaaa5555ffff0000' },
      visibleTextBlocks: [{ region: 'main', text: 'Eastern Side Hallway Corridor' }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Ascend Staircase', disabled: false, bbox: { x: 10, y: 10, width: 120, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Inspect Tapestry', disabled: false, bbox: { x: 140, y: 10, width: 120, height: 30 } },
      ],
    })
    const unboundBranchCObs = makeDummyObs({
      observationId: 'ub-a2',
      surfaceHash: 'rev-ub-a2',
      url: 'https://mock.local/obs-deck',
      frameMetrics: { meanLuminance: 130, isDarkFrame: false, perceptualHash: '0f0f0f0ff0f0f0f0' },
      visibleTextBlocks: [{ region: 'main', text: 'Skyline Observation Deck' }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Telescope', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Balcony Rail', disabled: false, bbox: { x: 120, y: 10, width: 100, height: 30 } },
      ],
    })
    const unboundOriginSketch = buildSemanticObservationSketch({
      observation: unboundOriginObs,
      stepIndex: 2,
      timelineEpoch: 0,
      sceneKey: 'hub',
    })
    const unboundRefl = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
      policy: { recoveryTtlSteps: 2 },
    })
    const unboundReg = createAgentModelAdapterRegistry()
    unboundRefl.pendingEvaluations.push({
      eventId: 'mrs-unbound-1',
      timelineEpoch: 0,
      triggerStep: 1,
      appliedStep: 2,
      evaluateAtStep: 3,
      triggerReason: 'pressure_fast',
      verdict: {
        classification: 'navigation_oscillation',
        diagnosisSummary: 'Try side hall',
        retractMemoryKeys: [],
        evidenceStepIndices: [1],
        confidence: 0.9,
      },
      retractedMemoryKeys: [],
      originHubId: unboundOriginSketch.decisionHubId,
      originHubSketch: unboundOriginSketch,
      activeObjectiveIdAtApply: undefined,
      scoreAtApply: undefined,
      pressureAtTrigger: { fast: 0.85, slow: 0.5 },
      filmstripSteps: [1, 2],
      redirectCount: 0,
      dismissExemptCount: 0,
      sawProbeSucceeded: false,
      pendingAlternativeExit: false,
      resolvedOriginFocusTrapViaCursorShift: false,
      sawAlternativeBranch: false,
      sawCausalBreakthroughOnAlternativeBranch: false,
      sawCertifiedMilestone: false,
      returnedToOriginHubAfterExit: false,
      relapsedCooledActionInSecondHalf: false,
    })
    await recordStepAndMaybeScheduleReflection({
      state: unboundRefl,
      sessionId: 'ub-sess',
      gameId: 'ub-game',
      goal: 'Explore',
      goalMode: 'autonomous',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 2,
      beforeObservation: unboundOriginObs,
      afterObservation: unboundBranchBObs,
      beforeSceneKey: 'hub',
      afterSceneKey: 'side_hall',
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Side Hall' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: unboundReg,
    })
    const unboundStep3 = await recordStepAndMaybeScheduleReflection({
      state: unboundRefl,
      sessionId: 'ub-sess',
      gameId: 'ub-game',
      goal: 'Explore',
      goalMode: 'autonomous',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 3,
      beforeObservation: unboundBranchBObs,
      afterObservation: unboundBranchCObs,
      beforeSceneKey: 'side_hall',
      afterSceneKey: 'obs_deck',
      newNonDarkLandmarkPlaceId: 'place-landmark-009',
      addedEpisodicBeatsThisStep: [{
        beatId: 'beat-1-s3',
        stepIndex: 3,
        summary: 'Reached scenic observation deck overlooking valley',
        lineRange: [0, 2],
        kind: 'curated',
      }],
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Continue' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: unboundReg,
    })
    expect(unboundStep3.certifiedMilestoneKey).toBeDefined()
    expect(unboundRefl.emittedRecoveryEvents).toHaveLength(1)
    expect(unboundRefl.emittedRecoveryEvents[0]?.outcomeGrade).toBe('R2')

    // (d) `M13-1-R7 P0-01.1`: Missing pre-attribute (`unknown -> true`), stale `observedAtStep` on `entity_attr_equals`,
    //     cross-scene equality, metadata-less legacy `attrs` bag, and missing score baseline ALL fail strong proof!
    let eqBeforeMissingAttr = createGenericEntityTable()
    eqBeforeMissingAttr = upsertEntityRecord(eqBeforeMissingAttr, {
      entityKey: 'vault_seal',
      kind: 'flag',
      label: 'Vault Seal',
      attributeOrigin: 'world_observed',
      observedPhase: 'before',
      sceneKey: 'vault_hall',
      attrs: { inspected: true }, // `unlocked` is MISSING (`unknown`, NOT `false`!)
      stepIndex: 7,
    })
    const eqAfterTrue = upsertEntityRecord(eqBeforeMissingAttr, {
      entityKey: 'vault_seal',
      kind: 'flag',
      label: 'Vault Seal',
      attributeOrigin: 'world_observed',
      observedPhase: 'after',
      sceneKey: 'vault_hall',
      attrs: { unlocked: true },
      stepIndex: 7,
    })
    const missingPreAttrEq = evaluateSemanticPredicate(
      { kind: 'entity_attr_equals', entityKey: 'vault_seal', attr: 'unlocked', expected: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: eqAfterTrue, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: eqBeforeMissingAttr, requireWorldObservedEntities: true },
    )
    expect(missingPreAttrEq.proof?.newlySatisfied).toBe(false)
    expect(missingPreAttrEq.proof?.strongProof).toBe(false)

    // Stale `observedAtStep` (`step 2` vs `currentStepIndex: 7`) on `entity_attr_equals` -> `newlySatisfied: false, strongProof: false`!
    let staleEqBefore = createGenericEntityTable()
    staleEqBefore = upsertEntityRecord(staleEqBefore, {
      entityKey: 'vault_seal',
      kind: 'flag',
      label: 'Vault Seal',
      attributeOrigin: 'world_observed',
      observedPhase: 'before',
      sceneKey: 'vault_hall',
      attrs: { unlocked: false },
      stepIndex: 2,
    })
    const stalePreEq = evaluateSemanticPredicate(
      { kind: 'entity_attr_equals', entityKey: 'vault_seal', attr: 'unlocked', expected: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: eqAfterTrue, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: staleEqBefore, requireWorldObservedEntities: true },
    )
    expect(stalePreEq.proof?.newlySatisfied).toBe(false)
    expect(stalePreEq.proof?.strongProof).toBe(false)

    // Cross-scene `entity_attr_equals` (`vault_annex` vs `vault_hall`) -> `newlySatisfied: false, strongProof: false`!
    let crossSceneEqBefore = createGenericEntityTable()
    crossSceneEqBefore = upsertEntityRecord(crossSceneEqBefore, {
      entityKey: 'vault_seal',
      kind: 'flag',
      label: 'Vault Seal',
      attributeOrigin: 'world_observed',
      observedPhase: 'before',
      sceneKey: 'vault_annex',
      attrs: { unlocked: false },
      stepIndex: 7,
    })
    const crossSceneEq = evaluateSemanticPredicate(
      { kind: 'entity_attr_equals', entityKey: 'vault_seal', attr: 'unlocked', expected: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: eqAfterTrue, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: crossSceneEqBefore, requireWorldObservedEntities: true },
    )
    expect(crossSceneEq.proof?.newlySatisfied).toBe(false)
    expect(crossSceneEq.proof?.strongProof).toBe(false)

    // Metadata-less legacy `attrs` bag (no `worldObservedMeta`) -> REJECTED!
    const legacyNoMetaBefore = {
      entities: {
        vault_seal: {
          entityKey: 'vault_seal',
          kind: 'flag' as const,
          label: 'Vault Seal',
          attrs: { unlocked: false, power: 1 },
          worldObservedAttrs: { unlocked: false, power: 1 },
          sceneKey: 'vault_hall',
          updatedAtStep: 7,
        },
      },
    }
    const legacyNoMetaAfter = {
      entities: {
        vault_seal: {
          entityKey: 'vault_seal',
          kind: 'flag' as const,
          label: 'Vault Seal',
          attrs: { unlocked: true, power: 5 },
          worldObservedAttrs: { unlocked: true, power: 5 },
          sceneKey: 'vault_hall',
          updatedAtStep: 7,
        },
      },
    }
    expect(evaluateSemanticPredicate(
      { kind: 'entity_attr_equals', entityKey: 'vault_seal', attr: 'unlocked', expected: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: legacyNoMetaAfter, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: legacyNoMetaBefore, requireWorldObservedEntities: true },
    ).satisfied).toBe(false)
    expect(evaluateSemanticPredicate(
      { kind: 'entity_attr_increased', entityKey: 'vault_seal', attr: 'power', baselineValue: 1, minDelta: 2 },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: legacyNoMetaAfter },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: legacyNoMetaBefore },
    ).satisfied).toBe(false)

    // Missing score baseline (`baselineScore: undefined`, `beforeContext.evalState.objectiveScore: undefined`) -> `newlySatisfied: false, strongProof: false`!
    expect(evaluateSemanticPredicate(
      { kind: 'score_increased' },
      { observation: makeDummyObs(), evalState: { isTerminal: false, objectiveScore: 5 } },
      { observation: makeDummyObs(), evalState: { isTerminal: false } },
    ).satisfied).toBe(false)
    const scoreAtLeastMissingPre = evaluateSemanticPredicate(
      { kind: 'score_at_least', minScore: 5 },
      { observation: makeDummyObs(), evalState: { isTerminal: false, objectiveScore: 5 } },
      { observation: makeDummyObs(), evalState: { isTerminal: false } },
    )
    expect(scoreAtLeastMissingPre.proof?.newlySatisfied).toBe(false)
    expect(scoreAtLeastMissingPre.proof?.strongProof).toBe(false)

    // Positive control on `entity_attr_equals`: confirmed `false -> true` with matching `stepIndex`, `sceneKey`, and `'before' -> 'after'` phases!
    let confirmedFalseEqBefore = createGenericEntityTable()
    confirmedFalseEqBefore = upsertEntityRecord(confirmedFalseEqBefore, {
      entityKey: 'vault_seal',
      kind: 'flag',
      label: 'Vault Seal',
      attributeOrigin: 'world_observed',
      observedPhase: 'before',
      sceneKey: 'vault_hall',
      attrs: { unlocked: false },
      stepIndex: 7,
    })
    const confirmedEq = evaluateSemanticPredicate(
      { kind: 'entity_attr_equals', entityKey: 'vault_seal', attr: 'unlocked', expected: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: eqAfterTrue, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'vault_hall', currentStepIndex: 7, entityTable: confirmedFalseEqBefore, requireWorldObservedEntities: true },
    )
    expect(confirmedEq.satisfied).toBe(true)
    expect(confirmedEq.proof?.newlySatisfied).toBe(true)
    expect(confirmedEq.proof?.strongProof).toBe(true)

    // (e) `M13-1-R7 P0-01.2`: Unbound objective (`activeObjectiveIdAtApply: undefined`) with REAL `objectiveScore` increase (`0 -> 10`)
    //     MUST STILL cap at `R2` (`0` `R3`!), whereas bound active objective instance with fresh strong completion earns `R3`!
    const unboundScoreRefl = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
      policy: { recoveryTtlSteps: 2 },
      initialScore: 0,
    })
    unboundScoreRefl.pendingEvaluations.push({
      eventId: 'mrs-unbound-score-1',
      timelineEpoch: 0,
      triggerStep: 1,
      appliedStep: 2,
      evaluateAtStep: 3,
      triggerReason: 'pressure_fast',
      verdict: {
        classification: 'navigation_oscillation',
        diagnosisSummary: 'Try side hall',
        retractMemoryKeys: [],
        evidenceStepIndices: [1],
        confidence: 0.9,
      },
      retractedMemoryKeys: [],
      originHubId: unboundOriginSketch.decisionHubId,
      originHubSketch: unboundOriginSketch,
      activeObjectiveIdAtApply: undefined,
      scoreAtApply: 0,
      pressureAtTrigger: { fast: 0.85, slow: 0.5 },
      filmstripSteps: [1, 2],
      redirectCount: 0,
      dismissExemptCount: 0,
      sawProbeSucceeded: false,
      pendingAlternativeExit: false,
      resolvedOriginFocusTrapViaCursorShift: false,
      sawAlternativeBranch: false,
      sawCausalBreakthroughOnAlternativeBranch: false,
      sawCertifiedMilestone: false,
      returnedToOriginHubAfterExit: false,
      relapsedCooledActionInSecondHalf: false,
    })
    await recordStepAndMaybeScheduleReflection({
      state: unboundScoreRefl,
      sessionId: 'ub-score-sess',
      gameId: 'ub-score-game',
      goal: 'Explore',
      goalMode: 'autonomous',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 2,
      beforeObservation: unboundOriginObs,
      afterObservation: unboundBranchBObs,
      beforeSceneKey: 'hub',
      afterSceneKey: 'side_hall',
      beforeScore: 0,
      afterScore: 0,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Side Hall' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: unboundReg,
    })
    const unboundScoreStep3 = await recordStepAndMaybeScheduleReflection({
      state: unboundScoreRefl,
      sessionId: 'ub-score-sess',
      gameId: 'ub-score-game',
      goal: 'Explore',
      goalMode: 'autonomous',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 3,
      beforeObservation: unboundBranchBObs,
      afterObservation: unboundBranchCObs,
      beforeSceneKey: 'side_hall',
      afterSceneKey: 'obs_deck',
      beforeScore: 0,
      afterScore: 10, // Real objectiveScore increase 0 -> 10 WITHOUT bound objective!
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Telescope' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: unboundReg,
    })
    expect(unboundScoreStep3.certifiedMilestoneKey).toBe('score:10')
    expect(unboundScoreRefl.emittedRecoveryEvents).toHaveLength(1)
    expect(unboundScoreRefl.emittedRecoveryEvents[0]?.outcomeGrade).toBe('R2')

    // Positive control: bound `activeObjectiveIdAtApply` + matching `objectiveInstanceId` + fresh strong completion earns `R3`!
    const boundR3Refl = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
      policy: { recoveryTtlSteps: 3 },
      initialScore: 0,
    })
    boundR3Refl.pendingEvaluations.push({
      eventId: 'mrs-bound-r3',
      timelineEpoch: 0,
      triggerStep: 1,
      appliedStep: 2,
      evaluateAtStep: 4,
      triggerReason: 'pressure_fast',
      verdict: {
        classification: 'navigation_oscillation',
        diagnosisSummary: 'Unlock vault seal',
        retractMemoryKeys: [],
        evidenceStepIndices: [1],
        confidence: 0.9,
      },
      retractedMemoryKeys: [],
      originHubId: unboundOriginSketch.decisionHubId,
      originHubSketch: unboundOriginSketch,
      activeObjectiveIdAtApply: 'obj-unlock-seal',
      activeObjectiveInstanceIdAtApply: 'objinst:obj-unlock-seal:s1:1',
      scoreAtApply: 0,
      pressureAtTrigger: { fast: 0.85, slow: 0.5 },
      filmstripSteps: [1, 2],
      redirectCount: 0,
      dismissExemptCount: 0,
      sawProbeSucceeded: false,
      pendingAlternativeExit: false,
      resolvedOriginFocusTrapViaCursorShift: false,
      sawAlternativeBranch: false,
      sawCausalBreakthroughOnAlternativeBranch: false,
      sawCertifiedMilestone: false,
      returnedToOriginHubAfterExit: false,
      relapsedCooledActionInSecondHalf: false,
    })
    await recordStepAndMaybeScheduleReflection({
      state: boundR3Refl,
      sessionId: 'bound-r3-sess',
      gameId: 'bound-r3-game',
      goal: 'Unlock seal',
      goalMode: 'directed',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 2,
      beforeObservation: unboundOriginObs,
      afterObservation: unboundBranchBObs,
      beforeSceneKey: 'hub',
      afterSceneKey: 'vault_hall',
      completedSubgoalsThisStep: [{
        objectiveId: 'obj-unlock-seal',
        objectiveInstanceId: 'objinst:obj-unlock-seal:s1:1',
        title: 'Unlock Seal',
        advanceWhen: { kind: 'entity_attr_equals', entityKey: 'vault_seal', attr: 'unlocked', expected: true },
        maxStepsBudget: 6,
        status: 'completed',
        stepsSpent: 2,
        completedAtStep: 2,
        completionProof: confirmedEq.proof,
      }],
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Unlock' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: unboundReg,
    })
    expect(boundR3Refl.emittedRecoveryEvents).toHaveLength(1)
    expect(boundR3Refl.emittedRecoveryEvents[0]?.outcomeGrade).toBe('R3')
  })

  it('m13-1-r7 r02: protects historical missing-subject leads from Curator subject fabrication', () => {
    //    Historical Lead lacking `subjectId` / `targetSceneHint` / `requiredPrerequisite` edited by Curator
    //    (`title` / `targetSceneHint` / `requiredPrerequisite` supplied in patch) -> `subjectId` stays `undefined`
    //    and Lead CANNOT self-resolve via the edited fields!
    // =========================================================================
    const legacyLeadTimeline = createTimelineMemoryState({
      leadLedger: {
        revision: 1,
        leads: {
          old_unanchored_lead: {
            leadId: 'old_unanchored_lead',
            kind: 'narrative_mystery',
            title: 'Strange rumour heard earlier',
            evidenceQuote: 'Someone whispered in the dark.',
            status: 'actionable',
            priority: 7,
            attempts: 0,
            createdAtStep: 1,
            updatedAtStep: 1,
          },
        },
      },
    })
    const patchedCurator = applyValidatedCuratorPatch({
      patch: {
        discardedLineRanges: [],
        entityUpserts: [],
        obsoleteFactKeys: [],
        leadUpdates: [
          {
            leadId: 'old_unanchored_lead',
            kind: 'locked_obstacle',
            title: 'vault_chamber',
            targetSceneHint: 'vault_chamber',
            requiredPrerequisite: 'astral_key',
            status: 'actionable',
            priority: 9,
          },
          {
            leadId: 'fresh_anchored_lead',
            kind: 'locked_obstacle',
            title: 'Enter Vault Chamber',
            targetSceneHint: 'vault_chamber',
            status: 'actionable',
            priority: 9,
          },
        ],
        episodicBeat: null,
        persistentRuleCandidates: [],
      },
      stepIndex: 4,
      rangeStart: 0,
      rangeEnd: 1,
      timeline: legacyLeadTimeline,
      entityTable: createGenericEntityTable(),
      memoryLedger: createGenericMemoryLedger(),
      persistentRuleCandidates: [],
    })
    const editedOldLead = patchedCurator.timeline.leadLedger.leads.old_unanchored_lead!
    const createdFreshLead = patchedCurator.timeline.leadLedger.leads.fresh_anchored_lead!
    expect(editedOldLead.subjectId).toBeUndefined()
    expect(editedOldLead.targetSceneHint).toBeUndefined()
    expect(editedOldLead.requiredPrerequisite).toBeUndefined()
    expect(createdFreshLead.subjectId).toBe('vault_chamber')
    const realVaultProof = evaluateSemanticPredicate(
      { kind: 'scene_matches', prefixOrExact: 'vault_chamber' },
      { observation: makeDummyObs(), currentSceneKey: 'vault_chamber' },
      { observation: makeDummyObs(), currentSceneKey: 'foyer' },
    )
    const realVaultSubgoal = {
      objectiveId: 'sub-real-vault',
      title: 'vault_chamber',
      advanceWhen: { kind: 'scene_matches' as const, prefixOrExact: 'vault_chamber' },
      maxStepsBudget: 6,
      status: 'completed' as const,
      stepsSpent: 1,
      completionProof: realVaultProof.proof,
    }
    expect(canResolveLeadWithCertifiedSubgoal({ ...editedOldLead, objectiveId: 'sub-real-vault' }, realVaultSubgoal)).toBe(false)
    expect(canResolveLeadWithCertifiedSubgoal({ ...createdFreshLead, objectiveId: 'sub-real-vault' }, realVaultSubgoal)).toBe(true)
  })

  it('m13-1-r7 r03: enforces transactional 6-layer arbitration, single-active Lead demotion on bookmark resume, and pending skip-forward', async () => {
    //    (a) True ALL-6-LAYER same-turn competition including a ready `resume_bookmark` (200) alongside
    //        `terminal_recovery` (600), `emergency_survival` (500), `locked_logistics` (400), `hypothesis_verification` (300),
    //        and `standard_p0_p1_p2` (100);
    //    (b) Transactional `resume_bookmark` (200) preempting an active `standard_p0_p1_p2` (100) subgoal inside a live session
    //        (suspending the lower-ranked active goal FIRST so Coordinator and ObjectiveTree stay 100% in sync!).
    // =========================================================================
    const trueSixState = createCampaignCoordinatorState({
      campaignId: 'r03-true-6layer',
      rootIntent: 'True 6-layer competition',
      maxCampaignActions: 30,
    })
    trueSixState.goals['g-bm'] = {
      goalId: 'g-bm',
      level: 'tactical',
      title: 'Bookmarked Goal',
      status: 'suspended',
      frontierFingerprint: 'hub',
      resumePredicates: [],
      prerequisiteGoalIds: [],
      successSignals: [],
      falsificationSignals: [],
      evidenceRefs: [],
      activeStepsSpent: 2,
      lastVerifiedProgressStep: 1,
    }
    trueSixState.bookmarks.push({
      bookmarkId: 'bm:g-bm',
      campaignId: 'r03-true-6layer',
      timelineEpoch: 0,
      parentGoalId: 'root',
      suspendedObjectiveId: 'g-bm',
      suspendedLayer: 'standard_p0_p1_p2',
      preemptingObjectiveId: 'done-preemptor',
      preemptingInstanceId: 'pinst:done-preemptor:1',
      linkedLeadIds: [],
      frontierFingerprint: 'hub',
      resumePredicates: [],
      remainingActiveBudget: 6,
      progressEvidenceRefs: [],
      suspendedAtStep: 1,
      reason: 'preempted',
    })
    const allSixCandidates = [
      { layer: 'standard_p0_p1_p2' as const, goalId: 'g-std', title: 'Std', reason: 'r', objectiveSpec: { objectiveId: 'g-std', title: 'Std', advanceWhen: { kind: 'canonical_progress' as const }, maxStepsBudget: 5 } },
      { layer: 'resume_bookmark' as const, goalId: 'g-bm', title: 'BM', reason: 'r', objectiveSpec: { objectiveId: 'g-bm', title: 'BM', advanceWhen: { kind: 'canonical_progress' as const }, maxStepsBudget: 5 } },
      { layer: 'hypothesis_verification' as const, goalId: 'g-hyp', title: 'Hyp', reason: 'r', objectiveSpec: { objectiveId: 'g-hyp', title: 'Hyp', advanceWhen: { kind: 'canonical_progress' as const }, maxStepsBudget: 5 } },
      { layer: 'locked_logistics' as const, goalId: 'g-log', title: 'Log', reason: 'r', objectiveSpec: { objectiveId: 'g-log', title: 'Log', advanceWhen: { kind: 'canonical_progress' as const }, maxStepsBudget: 5 } },
      { layer: 'emergency_survival' as const, goalId: 'g-surv', title: 'Surv', reason: 'r', objectiveSpec: { objectiveId: 'g-surv', title: 'Surv', advanceWhen: { kind: 'canonical_progress' as const }, maxStepsBudget: 5 } },
      { layer: 'terminal_recovery' as const, goalId: 'g-term', title: 'Term', reason: 'r', objectiveSpec: { objectiveId: 'g-term', title: 'Term', advanceWhen: { kind: 'canonical_progress' as const }, maxStepsBudget: 5 } },
    ]
    const expectedOrder = ['g-term', 'g-surv', 'g-log', 'g-hyp', 'g-bm', 'g-std']
    for (let drop = 0; drop < allSixCandidates.length; drop++) {
      const remaining = allSixCandidates.slice(0, allSixCandidates.length - drop)
      const pick = arbitrateCampaignObjectives({
        state: trueSixState,
        candidates: remaining,
        currentFrontierFingerprint: 'hub',
        verifiedPreemptorInstanceIds: new Set(['pinst:done-preemptor:1']),
        stepIndex: 2,
      })
      expect(pick.activatedGoalId).toBe(expectedOrder[drop])
    }

    // Live transactional `resume_bookmark` (200) preempting an active `standard_p0_p1_p2` (100) subgoal:
    const bmPreemptCoord = createCampaignCoordinatorState({
      campaignId: 'r03-bm-preempts-std',
      rootIntent: 'Bookmark outranks active standard',
      maxCampaignActions: 20,
    })
    bmPreemptCoord.activeGoalId = 'std-active-low'
    bmPreemptCoord.activeLayer = 'standard_p0_p1_p2'
    bmPreemptCoord.goals['std-active-low'] = {
      goalId: 'std-active-low',
      level: 'tactical',
      title: 'Low Standard Goal',
      status: 'active',
      frontierFingerprint: 'frontier_hub',
      resumePredicates: [],
      prerequisiteGoalIds: [],
      successSignals: [],
      falsificationSignals: [],
      evidenceRefs: [],
      activeStepsSpent: 1,
      lastVerifiedProgressStep: 1,
    }
    bmPreemptCoord.goals['suspended-high-A'] = {
      goalId: 'suspended-high-A',
      level: 'tactical',
      title: 'Suspended High Goal A',
      status: 'suspended',
      frontierFingerprint: 'frontier_hub',
      resumePredicates: [],
      prerequisiteGoalIds: [],
      successSignals: [],
      falsificationSignals: [],
      evidenceRefs: [],
      activeStepsSpent: 2,
      lastVerifiedProgressStep: 1,
    }
    bmPreemptCoord.verifiedPreemptorInstanceIds = ['pinst:surv:1']
    bmPreemptCoord.bookmarks.push({
      bookmarkId: 'bm:suspended-high-A',
      campaignId: 'r03-bm-preempts-std',
      timelineEpoch: 0,
      parentGoalId: 'root',
      suspendedObjectiveId: 'suspended-high-A',
      suspendedLayer: 'locked_logistics',
      preemptingObjectiveId: 'surv-done',
      preemptingInstanceId: 'pinst:surv:1',
      linkedLeadIds: [],
      frontierFingerprint: 'frontier_hub',
      resumePredicates: [],
      remainingActiveBudget: 8,
      progressEvidenceRefs: [],
      suspendedAtStep: 1,
      reason: 'preempted',
    })
    const bmPreemptObs = makeDummyObs({
      observationId: 'r03-bmp-0',
      surfaceHash: 'rev-r03-bmp-0',
      url: 'https://mock.local/r03-bmp',
      layerV2: { sceneKey: 'frontier_hub' },
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Continue', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
    })
    const bmPreemptLive = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r03-bmp-prof',
        gameId: 'r03_bookmark_preempts_standard',
        displayName: 'R03 Transactional Bookmark Preempts Standard',
        entryUrl: 'https://mock.local/r03-bmp',
        goal: 'Resume suspended goal A.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => bmPreemptObs,
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Continue', afterObservation: bmPreemptObs, evidenceRefs: ['ev-bmp'] }),
      },
      initialCampaignState: bmPreemptCoord,
      initialTimelineMemory: createTimelineMemoryState({
        leadLedger: {
          revision: 1,
          leads: {
            'lead-A': {
              leadId: 'lead-A',
              kind: 'locked_obstacle',
              title: 'Suspended High Goal A',
              subjectId: 'high_gate_a',
              evidenceQuote: 'High gate A',
              status: 'actionable',
              objectiveId: 'suspended-high-A',
              priority: 9,
              attempts: 0,
              createdAtStep: 1,
              updatedAtStep: 1,
            },
            'lead-low': {
              leadId: 'lead-low',
              kind: 'item_clue',
              title: 'Low Standard Goal',
              subjectId: 'low_clue',
              evidenceQuote: 'Low clue',
              status: 'active', // Currently ACTIVE before `resume_bookmark` preempts `std-active-low`!
              objectiveId: 'std-active-low',
              priority: 3,
              attempts: 0,
              createdAtStep: 1,
              updatedAtStep: 1,
            },
          },
        },
      }),
      initialObjectiveTree: {
        rootGoal: 'Resume suspended goal A.',
        revision: 1,
        subgoals: [
          {
            objectiveId: 'suspended-high-A',
            title: 'Suspended High Goal A',
            advanceWhen: { kind: 'text_matches', pattern: 'DONE_A' },
            maxStepsBudget: 10,
            status: 'suspended',
            stepsSpent: 2,
          },
          {
            objectiveId: 'std-active-low',
            title: 'Low Standard Goal',
            advanceWhen: { kind: 'text_matches', pattern: 'DONE_LOW' },
            maxStepsBudget: 8,
            status: 'active',
            stepsSpent: 1,
          },
        ],
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r03-bmp-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Step.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      goalMode: 'autonomous',
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    // Both Coordinator, ObjectiveTree, LeadLedger, budgets, and leases atomically suspended `std-active-low` and resumed `suspended-high-A`!
    expect(bmPreemptLive.campaignStateSnapshot?.activeGoalId).toBe('suspended-high-A')
    expect(bmPreemptLive.campaignStateSnapshot?.activeLayer).toBe('locked_logistics')
    expect(bmPreemptLive.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId === 'suspended-high-A')?.status).toBe('active')
    expect(bmPreemptLive.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId === 'std-active-low')?.status).toBe('suspended')
    // `M13-1-R7 P1-02`: `lead-low` MUST be demoted from `'active'` to `'actionable'`, leaving ONLY `lead-A` `'active'`!
    expect(bmPreemptLive.leadLedgerSnapshot?.leads['lead-A']?.status).toBe('active')
    expect(bmPreemptLive.leadLedgerSnapshot?.leads['lead-low']?.status).toBe('actionable')
    expect(Object.values(bmPreemptLive.leadLedgerSnapshot?.leads ?? {}).filter(l => l.status === 'active').map(l => l.leadId)).toEqual(['lead-A'])
    // New bookmark created for preempted `std-active-low` has a mandatory kernel-minted `kpinst:...` `preemptingInstanceId`!
    const createdLowBm = bmPreemptLive.campaignStateSnapshot?.bookmarks.find(b => b.suspendedObjectiveId === 'std-active-low')
    expect(createdLowBm?.preemptingInstanceId).toMatch(/^kpinst:suspended-high-A:/)
    expect(bmPreemptLive.campaignStateSnapshot?.activeObjectiveBudgets['suspended-high-A']?.effectiveMaxActiveSteps).toBe(10)
    expect(bmPreemptLive.campaignStateSnapshot?.progressLeases['suspended-high-A']?.leaseHorizonSteps).toBe(10)

    // Rejected/exhausted first `pending` subgoal in Stage 2 skips forward to activate second valid `pending` subgoal!
    const skipFirstPendingSpec = {
      objectiveId: 'pend-exhausted-1',
      title: 'Exhausted Pending 1',
      targetSceneKey: 'stalled_hall',
      advanceWhen: { kind: 'scene_matches' as const, prefixOrExact: 'stalled_hall' },
      maxStepsBudget: 4,
    }
    const stalledScope1 = resolveCanonicalObjectiveSpecScopeKey({ spec: skipFirstPendingSpec })
    const skipPendingCoord = createCampaignCoordinatorState({
      campaignId: 'r03-skip-pend',
      rootIntent: 'Skip exhausted first pending',
      maxCampaignActions: 20,
    })
    skipPendingCoord.leaseLedgerByScopeKey[stalledScope1] = {
      leaseScopeKey: stalledScope1,
      cumulativeActiveSteps: 4,
      stepsSinceLastRenewal: 4,
      leaseHorizonSteps: 4,
      leaseExtensionsCount: 0,
      effectiveMaxActiveSteps: 4,
      stalled: true,
    }
    const skipPendingRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r03-skip-pend-prof',
        gameId: 'r03_skip_first_pending',
        displayName: 'R03 Skip First Pending',
        entryUrl: 'https://mock.local/r03-skip',
        goal: 'Promote second pending.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => bmPreemptObs,
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Continue', afterObservation: bmPreemptObs, evidenceRefs: [] }),
      },
      initialCampaignState: skipPendingCoord,
      initialObjectiveTree: {
        rootGoal: 'Promote second pending.',
        revision: 1,
        subgoals: [
          { ...skipFirstPendingSpec, status: 'pending', stepsSpent: 0 },
          {
            objectiveId: 'pend-valid-2',
            title: 'Valid Pending 2',
            targetSceneKey: 'open_courtyard',
            advanceWhen: { kind: 'scene_matches', prefixOrExact: 'open_courtyard' },
            maxStepsBudget: 8,
            status: 'pending',
            stepsSpent: 0,
          },
        ],
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r03-skip-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Step.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(skipPendingRes.campaignStateSnapshot?.activeGoalId).toBe('pend-valid-2')
    expect(skipPendingRes.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId === 'pend-exhausted-1')?.status).toBe('abandoned')
    expect(skipPendingRes.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId === 'pend-valid-2')?.status).toBe('active')
    expect(skipPendingRes.campaignStateSnapshot?.activeObjectiveBudgets['pend-valid-2']?.effectiveMaxActiveSteps).toBe(8)
    expect(skipPendingRes.campaignStateSnapshot?.progressLeases['pend-valid-2']?.leaseHorizonSteps).toBe(8)
  })

  it('m13-1-r7 r04: enforces mandatory preemptingInstanceId, wipes rolled-back preemptor credit on restore, and blocks UI-only post-defeat reorg', async () => {
    //    (a) Repeated preemption with the SAME `goalId` (`'survival-rations'`): first instance (`pinst-1`) completes,
    //        then second preemption (`pinst-2`) suspends exploration again -> `pinst-1`'s old completion CANNOT unlock bookmark 2!
    //    (b) Post-defeat reorganization (`reorg-post-defeat-e0`) completes with `strongProof === true` via world-observed
    //        `campaign_recovery_state.post_defeat_stabilized` and unlocks its suspended exploration bookmark!
    // =========================================================================
    let repeatState = createCampaignCoordinatorState({
      campaignId: 'r04-repeat-preempt',
      rootIntent: 'Repeated same-ID preemption',
      maxCampaignActions: 30,
    })
    repeatState = arbitrateCampaignObjectives({
      state: repeatState,
      candidates: [{
        layer: 'standard_p0_p1_p2',
        goalId: 'explore-main',
        title: 'Explore Main',
        reason: 'init',
        objectiveSpec: { objectiveId: 'explore-main', title: 'Explore Main', advanceWhen: { kind: 'text_matches', pattern: 'END' }, maxStepsBudget: 12 },
      }],
      currentFrontierFingerprint: 'dungeon_f1',
      stepIndex: 1,
    }).state
    const firstPreempt = arbitrateCampaignObjectives({
      state: repeatState,
      candidates: [{
        layer: 'emergency_survival',
        goalId: 'survival-rations',
        preemptionInstanceId: 'pinst:survival-rations:1',
        title: 'Resupply Rations #1',
        reason: 'low_rations_1',
        objectiveSpec: { objectiveId: 'survival-rations', preemptionInstanceId: 'pinst:survival-rations:1', title: 'Resupply Rations #1', advanceWhen: { kind: 'text_matches', pattern: 'HEALED' }, maxStepsBudget: 8 },
      }],
      currentFrontierFingerprint: 'dungeon_f1',
      stepIndex: 2,
    })
    repeatState = firstPreempt.state
    // `M13-1-R8 P1-03`: Kernel ALWAYS mints fresh `kpinst:...` IDs and ignores candidate-supplied `preemptionInstanceId`!
    const kernelInst1 = firstPreempt.createdBookmark?.preemptingInstanceId
    expect(kernelInst1).toMatch(/^kpinst:survival-rations:/)
    expect(kernelInst1).not.toBe('pinst:survival-rations:1')
    repeatState.goals['survival-rations']!.status = 'verified'
    repeatState.verifiedPreemptorInstanceIds = [kernelInst1!]
    repeatState.activeGoalId = undefined
    repeatState.activeLayer = undefined
    const resumedAfterFirst = arbitrateCampaignObjectives({
      state: repeatState,
      candidates: [{
        layer: 'resume_bookmark',
        goalId: 'explore-main',
        title: 'Explore Main',
        reason: 'resume_1',
        objectiveSpec: repeatState.goals['explore-main']!.objectiveSpec!,
      }],
      currentFrontierFingerprint: 'dungeon_f1',
      verifiedPreemptorGoalIds: new Set(['survival-rations']),
      verifiedPreemptorInstanceIds: new Set([kernelInst1!]),
      stepIndex: 3,
    })
    expect(resumedAfterFirst.activatedGoalId).toBe('explore-main')
    repeatState = resumedAfterFirst.state

    // Second preemption with SAME `goalId: 'survival-rations'`, even attempting to replay `kernelInst1` -> kernel mints a DISTINCT fresh `kernelInst2`!
    const secondPreempt = arbitrateCampaignObjectives({
      state: repeatState,
      candidates: [{
        layer: 'emergency_survival',
        goalId: 'survival-rations',
        preemptionInstanceId: kernelInst1!,
        title: 'Resupply Rations #2',
        reason: 'low_rations_2',
        objectiveSpec: { objectiveId: 'survival-rations', preemptionInstanceId: kernelInst1!, title: 'Resupply Rations #2', advanceWhen: { kind: 'text_matches', pattern: 'HEALED' }, maxStepsBudget: 8 },
      }],
      currentFrontierFingerprint: 'dungeon_f2',
      stepIndex: 4,
    })
    repeatState = secondPreempt.state
    const kernelInst2 = secondPreempt.createdBookmark?.preemptingInstanceId
    expect(kernelInst2).toMatch(/^kpinst:survival-rations:/)
    expect(kernelInst2).not.toBe(kernelInst1)
    repeatState.activeGoalId = undefined
    repeatState.activeLayer = undefined

    // Premature resume passing old `verifiedPreemptorGoalIds: {'survival-rations'}` and `{kernelInst1}` MUST BE REJECTED!
    const prematureSecondResume = arbitrateCampaignObjectives({
      state: repeatState,
      candidates: [{
        layer: 'resume_bookmark',
        goalId: 'explore-main',
        title: 'Explore Main',
        reason: 'premature_resume_2',
        objectiveSpec: repeatState.goals['explore-main']!.objectiveSpec!,
      }],
      currentFrontierFingerprint: 'dungeon_f2',
      verifiedPreemptorGoalIds: new Set(['survival-rations']),
      verifiedPreemptorInstanceIds: new Set([kernelInst1!]),
      stepIndex: 5,
    })
    expect(prematureSecondResume.activatedGoalId).toBeUndefined()
    expect(prematureSecondResume.resumedBookmarkId).toBeUndefined()

    // Positive control: once `kernelInst2` completes, bookmark 2 unlocks cleanly!
    const validSecondResume = arbitrateCampaignObjectives({
      state: repeatState,
      candidates: [{
        layer: 'resume_bookmark',
        goalId: 'explore-main',
        title: 'Explore Main',
        reason: 'valid_resume_2',
        objectiveSpec: repeatState.goals['explore-main']!.objectiveSpec!,
      }],
      currentFrontierFingerprint: 'dungeon_f2',
      verifiedPreemptorGoalIds: new Set(['survival-rations']),
      verifiedPreemptorInstanceIds: new Set([kernelInst1!, kernelInst2!]),
      stepIndex: 6,
    })
    expect(validSecondResume.activatedGoalId).toBe('explore-main')

    // Live `reorg-post-defeat-e0` negative & positive controls (`M13-1-R7 P1-03`):
    // 1. Ordinary UI/menu change WITHOUT genuine world-observed `post_defeat_stabilized: false -> true` CANNOT complete `reorg-post-defeat-*`!
    // 2. Genuine world-observed `entity:campaign_recovery_state.post_defeat_stabilized: false -> true` DOES complete it strongly and unlocks bookmark!
    let reorgStep = 0
    const makeReorgObs = (
      scene: string,
      text: string,
      safeAnchor = false,
      stabilizedValue?: boolean,
    ): AtomicSurfaceObservation => makeDummyObs({
      observationId: `reorg-${++reorgStep}`,
      surfaceHash: `rev-reorg-${scene}-${reorgStep}`,
      url: `https://mock.local/reorg/${scene}`,
      layerV2: {
        sceneKey: scene,
        semantic: {
          ...(safeAnchor ? { 'entity:sanctuary_altar.safeAnchor': true } : {}),
          ...(stabilizedValue !== undefined ? { 'entity:campaign_recovery_state.post_defeat_stabilized': stabilizedValue } : {}),
        },
      },
      visibleTextBlocks: [{ region: 'main', text }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Move Forward', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      diffFromPrevious: makeUiDiff(true),
    })

    // Negative control: UI change without `post_defeat_stabilized` probe -> `reorg-post-defeat-e0` stays `'active'` and bookmark stays `'suspended'`!
    const townSanctuaryScopeKey = computeDomSceneScopeKey(makeReorgObs('town_sanctuary', 'Sanctuary', false))
    let negReorgObs = makeReorgObs('dungeon_arena', 'In arena', false)
    let negReorgTable = createGenericEntityTable()
    negReorgTable = upsertEntityRecord(negReorgTable, {
      entityKey: 'sanctuary_altar',
      kind: 'location',
      label: 'Sanctuary Altar',
      attributeOrigin: 'world_observed',
      sceneKey: townSanctuaryScopeKey,
      attrs: { safeAnchor: true },
      stepIndex: 0,
    })
    let negReorgExec = 0
    const reorgUiOnlyBlocked = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r04-reorg-neg',
        gameId: 'r04_reorg_ui_only_blocked',
        displayName: 'R04 Reorg UI Only Blocked',
        entryUrl: 'https://mock.local/reorg-neg',
        goal: 'Clear dungeon.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { loss: ['PARTY_WIPED_OUT'] } },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => negReorgObs,
        executeAction: async () => {
          negReorgExec += 1
          if (negReorgExec === 1)
            negReorgObs = makeReorgObs('town_sanctuary', 'PARTY_WIPED_OUT', true)
          else
            negReorgObs = makeReorgObs('town_sanctuary', 'Toggled inventory menu only', true) // NO `post_defeat_stabilized` probe!
          return { dispatched: true, actionSummary: 'click Move Forward', afterObservation: negReorgObs, evidenceRefs: [`ev-neg-${negReorgExec}`] }
        },
      },
      initialEntityTable: negReorgTable,
      initialObjectiveTree: {
        rootGoal: 'Clear dungeon.',
        revision: 1,
        subgoals: [{
          objectiveId: 'clear-boss-room',
          title: 'Clear Boss Room',
          advanceWhen: { kind: 'text_matches', pattern: 'BOSS_CLEARED' },
          maxStepsBudget: 10,
          status: 'active',
          stepsSpent: 1,
        }],
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'reorg-neg-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Act.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(reorgUiOnlyBlocked.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId.startsWith('reorg-post-defeat-'))?.status).toBe('active')
    expect(reorgUiOnlyBlocked.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'clear-boss-room')?.status).toBe('suspended')

    // Positive control: genuine world-observed `post_defeat_stabilized: false -> true` completes `reorg-post-defeat-e0` strongly & resumes bookmark!
    let reorgStep2 = 0
    let curReorg2 = makeReorgObs('dungeon_arena', 'In arena', false)
    let reorg2Exec = 0
    const reorgLive2 = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r04-reorg-prof-2',
        gameId: 'r04_post_defeat_reorg_unlock_2',
        displayName: 'R04 Post-Defeat Reorg Unlock 2',
        entryUrl: 'https://mock.local/reorg2',
        goal: 'Clear dungeon.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { loss: ['PARTY_WIPED_OUT'] } },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curReorg2,
        executeAction: async () => {
          reorg2Exec += 1
          reorgStep2 += 1
          if (reorg2Exec === 1)
            curReorg2 = makeReorgObs('town_sanctuary', 'PARTY_WIPED_OUT', true, false)
          else if (reorg2Exec === 2)
            curReorg2 = makeReorgObs('town_sanctuary', 'Reorganized and ready', true, true)
          else
            curReorg2 = makeReorgObs('dungeon_arena', 'Returned to arena', false)
          return { dispatched: true, actionSummary: 'click Move Forward', afterObservation: curReorg2, evidenceRefs: [`ev-r2-${reorgStep2}`] }
        },
      },
      initialEntityTable: structuredClone(negReorgTable),
      initialObjectiveTree: {
        rootGoal: 'Clear dungeon.',
        revision: 1,
        subgoals: [{
          objectiveId: 'clear-boss-room',
          title: 'Clear Boss Room',
          advanceWhen: { kind: 'text_matches', pattern: 'BOSS_CLEARED' },
          maxStepsBudget: 10,
          status: 'active',
          stepsSpent: 1,
        }],
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'reorg-m2',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Act.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const completedReorgNode = reorgLive2.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId.startsWith('reorg-post-defeat-'))
    const resumedBossNode = reorgLive2.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'clear-boss-room')
    expect(completedReorgNode?.status).toBe('completed')
    expect(completedReorgNode?.completionProof?.strongProof).toBe(true)
    expect(resumedBossNode?.status).toBe('active')
    expect(resumedBossNode?.resumedFromBookmark).toBe(true)

    // Checkpoint rollback MUST wipe rolled-back `verifiedPreemptorInstanceIds` from BOTH session and `campaignState` (`M13-1-R7 P1-03`):
    // Save checkpoint while `explore-main` is suspended waiting on `pinst:surv-roll:1` -> complete `surv-roll` -> restore checkpoint ->
    // `verifiedPreemptorInstanceIds` MUST be empty (`[]`) and `explore-main` bookmark MUST remain locked (`status: 'suspended'`)!
    let rollTurn = 0
    let rollStepIdx = 0
    const makeRollObs = (hpVal: number, label: string): AtomicSurfaceObservation => makeDummyObs({
      observationId: `roll-${++rollStepIdx}`,
      surfaceHash: `rev-roll-${hpVal}-${rollStepIdx}`,
      url: 'https://mock.local/roll-preempt',
      layerV2: {
        sceneKey: 'frontier_camp',
        semantic: { 'entity:hero_squad.hp': hpVal },
      },
      visibleTextBlocks: [{ region: 'main', text: label }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Act', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Inspect', disabled: false, bbox: { x: 130, y: 10, width: 100, height: 30 } },
      ],
      diffFromPrevious: makeUiDiff(true),
    })
    let curRollObs = makeRollObs(10, 'Low HP at camp')
    const rollSavedSlots = new Map<string, AtomicSurfaceObservation>()
    const rollCoord = createCampaignCoordinatorState({
      campaignId: 'r04-rollback-preemptor',
      rootIntent: 'Rollback preemptor credit',
      maxCampaignActions: 20,
    })
    rollCoord.activeGoalId = 'surv-roll'
    rollCoord.activeLayer = 'emergency_survival'
    rollCoord.goals['explore-main'] = {
      goalId: 'explore-main',
      level: 'tactical',
      title: 'Explore Main',
      status: 'suspended',
      frontierFingerprint: 'frontier_camp',
      resumePredicates: [],
      prerequisiteGoalIds: [],
      successSignals: [],
      falsificationSignals: [],
      evidenceRefs: [],
      activeStepsSpent: 1,
      lastVerifiedProgressStep: 1,
    }
    rollCoord.goals['surv-roll'] = {
      goalId: 'surv-roll',
      preemptionInstanceId: 'pinst:surv-roll:1',
      level: 'tactical',
      title: 'Heal Squad',
      status: 'active',
      frontierFingerprint: 'frontier_camp',
      resumePredicates: [],
      prerequisiteGoalIds: [],
      successSignals: [],
      falsificationSignals: [],
      evidenceRefs: [],
      activeStepsSpent: 0,
      lastVerifiedProgressStep: 1,
    }
    rollCoord.bookmarks.push({
      bookmarkId: 'bm:explore-main:s1',
      campaignId: 'r04-rollback-preemptor',
      timelineEpoch: 0,
      parentGoalId: 'root',
      suspendedObjectiveId: 'explore-main',
      suspendedLayer: 'standard_p0_p1_p2',
      preemptingObjectiveId: 'surv-roll',
      preemptingInstanceId: 'pinst:surv-roll:1',
      linkedLeadIds: [],
      frontierFingerprint: 'frontier_camp',
      resumePredicates: [],
      remainingActiveBudget: 8,
      progressEvidenceRefs: [],
      suspendedAtStep: 1,
      reason: 'low_hp',
    })
    let rollSavedSlotId = ''
    const rollAllowedRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r04-roll-prof-2',
        gameId: 'r04_rollback_wipes_preemptor_credit_2',
        displayName: 'R04 Rollback Wipes Preemptor Credit 2',
        entryUrl: 'https://mock.local/roll-preempt-2',
        goal: 'Explore main.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
          checkpoint: { slots: 'unbounded' },
        },
        observe: async () => curRollObs,
        checkpoint: async () => {
          rollSavedSlotId = 'cp-before-heal'
          rollSavedSlots.set(rollSavedSlotId, curRollObs)
          return { slotId: rollSavedSlotId }
        },
        restore: async (slotId) => {
          curRollObs = rollSavedSlots.get(slotId) ?? curRollObs
          return { observation: curRollObs }
        },
        executeAction: async () => {
          if (rollTurn <= 2)
            curRollObs = makeRollObs(90, 'Healed to 90')
          else
            curRollObs = makeRollObs(12, 'Unhealed after restore')
          return { dispatched: true, actionSummary: 'click Act', afterObservation: curRollObs, evidenceRefs: ['ev-roll-2'] }
        },
      },
      initialCampaignState: structuredClone(rollCoord),
      initialObjectiveTree: {
        rootGoal: 'Explore main.',
        revision: 1,
        subgoals: [
          {
            objectiveId: 'explore-main',
            title: 'Explore Main',
            advanceWhen: { kind: 'text_matches', pattern: 'MAIN_CLEARED' },
            maxStepsBudget: 10,
            status: 'suspended',
            stepsSpent: 1,
          },
          {
            objectiveId: 'surv-roll',
            preemptionInstanceId: 'pinst:surv-roll:1',
            title: 'Heal Squad',
            advanceWhen: { kind: 'entity_attr_increased', entityKey: 'hero_squad', attr: 'hp', baselineValue: 10, minDelta: 40 },
            maxStepsBudget: 8,
            goalRole: 'maintenance',
            status: 'active',
            stepsSpent: 0,
          },
        ],
      },
      modelAdapter: {
        invoke: async (inv) => {
          rollTurn += 1
          if (rollTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'roll-m2',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'Before heal' }, rationale: 'Save.' }),
              latencyMs: 1,
            }
          }
          if (rollTurn === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'roll-m2',
              model: 'mock',
              output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Heal.' }),
              latencyMs: 1,
            }
          }
          if (rollTurn === 3) {
            return {
              requestId: inv.requestId,
              adapterId: 'roll-m2',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: rollSavedSlotId, reason: 'rollback_test' }, rationale: 'Restore.' }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'roll-m2',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Post-restore step without healing.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      campaignMode: true,
      runPolicy: createAutonomousCampaignRunPolicy({
        checkpoint: 'exploration',
      }),
      tuning: { promptMode: 'v3.2' },
    })
    expect(rollAllowedRes.restoresUsed).toBe(1)
    // Rolled-back `pinst:surv-roll:1` MUST NOT remain in `verifiedPreemptorInstanceIds`, and `explore-main` MUST remain `'suspended'`!
    expect(rollAllowedRes.campaignStateSnapshot?.verifiedPreemptorInstanceIds ?? []).toEqual([])
    expect(rollAllowedRes.objectiveTreeSnapshot?.subgoals.find(s => s.objectiveId === 'explore-main')?.status).toBe('suspended')
    expect(rollAllowedRes.campaignStateSnapshot?.activeGoalId).toBe('surv-roll')
  })

  it('m13-1-r7 r05: blocks scope budget inflation from historical extended nodes and blocks bookmark resume on exhausted scopes', () => {
    //    Same canonical scope spent `7/8` steps without renewal, then Planner re-creates the subgoal proposing
    //    `maxStepsBudget: 16` -> stays strictly capped at `8` (`7/8`), NEVER inflating to `16`!
    //    Once `8/8` (`stalled: true`), all activation entrypoints reject activation (`'abandoned'` / no-op)!
    // =========================================================================
    const r05Spec8 = {
      objectiveId: 'reach-north-tower-v1',
      title: 'Reach North Tower',
      targetSceneKey: 'north_tower',
      advanceWhen: { kind: 'scene_matches' as const, prefixOrExact: 'north_tower' },
      maxStepsBudget: 8,
    }
    const r05ScopeKey = resolveCanonicalObjectiveSpecScopeKey({ spec: r05Spec8 })
    const ledgerAt7Of8 = {
      [r05ScopeKey]: {
        leaseScopeKey: r05ScopeKey,
        cumulativeActiveSteps: 7,
        stepsSinceLastRenewal: 7,
        leaseHorizonSteps: 8,
        leaseExtensionsCount: 0,
        effectiveMaxActiveSteps: 8,
        stalled: false,
      },
    }
    const plannerInflatedTree = applyPlannerSubgoals(
      { rootGoal: 'Tower', revision: 1, subgoals: [] },
      [{
        ...r05Spec8,
        objectiveId: 'reach-north-tower-v2-inflated',
        maxStepsBudget: 16, // Planner tries to double budget from 8 to 16 without progress!
      }],
      8,
      { leaseLedgerByScopeKey: ledgerAt7Of8 },
    )
    expect(plannerInflatedTree.subgoals[0]?.stepsSpent).toBe(7)
    expect(plannerInflatedTree.subgoals[0]?.maxStepsBudget).toBe(8)

    const coordAt7Of8 = createCampaignCoordinatorState({ campaignId: 'r05-cap', rootIntent: 'Tower', maxCampaignActions: 30 })
    coordAt7Of8.leaseLedgerByScopeKey = structuredClone(ledgerAt7Of8)
    const arbInflated = arbitrateCampaignObjectives({
      state: coordAt7Of8,
      candidates: [{
        layer: 'standard_p0_p1_p2',
        goalId: 'reach-north-tower-v2-inflated',
        title: 'Reach North Tower',
        reason: 'planner',
        objectiveSpec: { ...r05Spec8, objectiveId: 'reach-north-tower-v2-inflated', maxStepsBudget: 16 },
      }],
      currentFrontierFingerprint: 'courtyard',
      stepIndex: 8,
    })
    expect(arbInflated.state.activeObjectiveBudgets['reach-north-tower-v2-inflated']?.effectiveMaxActiveSteps).toBe(8)

    const ledgerAt8Of8Stalled = {
      [r05ScopeKey]: {
        ...ledgerAt7Of8[r05ScopeKey]!,
        cumulativeActiveSteps: 8,
        stepsSinceLastRenewal: 8,
        stalled: true,
      },
    }
    const stalledNode = createLeaseHydratedObjectiveNode({
      spec: { ...r05Spec8, maxStepsBudget: 16 },
      status: 'active',
      stepIndex: 9,
      leaseLedgerByScopeKey: ledgerAt8Of8Stalled,
    })
    expect(stalledNode.status).toBe('abandoned')
    coordAt7Of8.leaseLedgerByScopeKey = structuredClone(ledgerAt8Of8Stalled)
    const arbStalled = arbitrateCampaignObjectives({
      state: coordAt7Of8,
      candidates: [{
        layer: 'standard_p0_p1_p2',
        goalId: 'reach-north-tower-v3',
        title: 'Reach North Tower',
        reason: 'stalled_retry',
        objectiveSpec: { ...r05Spec8, objectiveId: 'reach-north-tower-v3', maxStepsBudget: 16 },
      }],
      currentFrontierFingerprint: 'courtyard',
      stepIndex: 9,
    })
    expect(arbStalled.activatedGoalId).toBeUndefined()

    // (a) Historical extended node (`leaseExtensionsCount: 3, maxStepsBudget: 28`) in `existingNodesForScope`
    //     MUST NOT override authoritative `leaseLedgerByScopeKey` (`effectiveMaxActiveSteps: 8, leaseHorizonSteps: 6`)!
    const historicalExtendedNode = {
      ...r05Spec8,
      objectiveId: 'reach-north-tower-old-ext',
      maxStepsBudget: 28,
      leaseHorizonSteps: 20,
      leaseExtensionsCount: 3,
      leaseScopeKey: r05ScopeKey,
      status: 'completed' as const,
      stepsSpent: 5,
    }
    const hydratedAgainstHistoricalExt = createLeaseHydratedObjectiveNode({
      spec: { ...r05Spec8, objectiveId: 'reach-north-tower-v4', maxStepsBudget: 20 },
      status: 'active',
      stepIndex: 8,
      leaseScopeKey: r05ScopeKey,
      leaseLedgerByScopeKey: {
        [r05ScopeKey]: {
          leaseScopeKey: r05ScopeKey,
          cumulativeActiveSteps: 5,
          stepsSinceLastRenewal: 3,
          leaseHorizonSteps: 6,
          leaseExtensionsCount: 0,
          effectiveMaxActiveSteps: 8,
          stalled: false,
        },
      },
      existingNodesForScope: [historicalExtendedNode],
    })
    expect(hydratedAgainstHistoricalExt.maxStepsBudget).toBe(8)
    expect(hydratedAgainstHistoricalExt.leaseHorizonSteps).toBe(6)

    // (b) Bookmark whose canonical scope was exhausted (`8/8` / `stalled: true`) while suspended MUST BE REJECTED
    //     on `resume_bookmark` across `arbitrateCampaignObjectives`, `resumeSuspendedSubgoal`, AND `synthesizeAutonomousObjectiveIfNeeded`!
    const exhaustedBmCoord = createCampaignCoordinatorState({
      campaignId: 'r05-exhausted-bm',
      rootIntent: 'Tower',
      maxCampaignActions: 30,
    })
    exhaustedBmCoord.leaseLedgerByScopeKey = structuredClone(ledgerAt8Of8Stalled)
    exhaustedBmCoord.goals['suspended-tower'] = {
      goalId: 'suspended-tower',
      level: 'tactical',
      title: 'Reach North Tower',
      status: 'suspended',
      objectiveSpec: r05Spec8,
      frontierFingerprint: 'courtyard',
      resumePredicates: [],
      prerequisiteGoalIds: [],
      successSignals: [],
      falsificationSignals: [],
      evidenceRefs: [],
      activeStepsSpent: 4,
      maxActiveStepsBudget: 8,
      lastVerifiedProgressStep: 1,
    }
    exhaustedBmCoord.bookmarks.push({
      bookmarkId: 'bm:suspended-tower',
      campaignId: 'r05-exhausted-bm',
      timelineEpoch: 0,
      parentGoalId: 'root',
      suspendedObjectiveId: 'suspended-tower',
      suspendedLayer: 'standard_p0_p1_p2',
      preemptingObjectiveId: 'preempt-tower-helper',
      preemptingInstanceId: 'pinst:preempt-tower-helper:1',
      linkedLeadIds: [],
      frontierFingerprint: 'courtyard',
      resumePredicates: [],
      remainingActiveBudget: 4,
      progressEvidenceRefs: [],
      suspendedAtStep: 4,
      reason: 'preempted',
    })
    const arbExhaustedBookmark = arbitrateCampaignObjectives({
      state: exhaustedBmCoord,
      candidates: [{
        layer: 'resume_bookmark',
        goalId: 'suspended-tower',
        title: 'Reach North Tower',
        reason: 'try_resume_exhausted_scope',
        objectiveSpec: r05Spec8,
      }],
      currentFrontierFingerprint: 'courtyard',
      verifiedPreemptorInstanceIds: new Set(['pinst:preempt-tower-helper:1']),
      stepIndex: 10,
    })
    expect(arbExhaustedBookmark.activatedGoalId).toBeUndefined()
    expect(arbExhaustedBookmark.resumedBookmarkId).toBeUndefined()

    const directResumeExhausted = resumeSuspendedSubgoal(
      {
        rootGoal: 'Tower',
        revision: 1,
        subgoals: [{
          ...r05Spec8,
          objectiveId: 'suspended-tower',
          leaseScopeKey: r05ScopeKey,
          status: 'suspended',
          stepsSpent: 4,
        }],
      },
      {
        objectiveId: 'suspended-tower',
        stepIndex: 10,
        leaseLedgerByScopeKey: ledgerAt8Of8Stalled,
      },
    )
    expect(directResumeExhausted.resumedNode).toBeUndefined()
    expect(directResumeExhausted.tree.subgoals[0]?.status).toBe('abandoned')
  })

  it('m13-1-r7 r06: wires live kernel interaction (subjectEntityId, effectId) into StateGraph across Local, BFS, and Pixel P2', async () => {
    //    Unified `(subjectEntityId, effectId)` across tombstones and P2 queries:
    //    - Same entity `ancient_chest` + same effect `'eff:loot_chest'` with CHANGED action signature (`'click:Open Chest'` -> `'press_key:e'`) -> SUPPRESSED!
    //    - Same entity `dual_lever` + SAME action signature (`'click:Pull Lever'`) with DIFFERENT effect (`'eff:raise_bridge'` vs `'eff:open_gate'`) -> NOT SUPPRESSED!
    // =========================================================================
    const chestTombId = computeCanonicalInteractionTombstoneIdentity('relic_room', 'click:Open Chest', {
      subjectEntityId: 'ancient_chest',
      effectId: 'eff:loot_chest',
    })
    const leverTombId = computeCanonicalInteractionTombstoneIdentity('relic_room', 'click:Pull Lever', {
      subjectEntityId: 'dual_lever',
      effectId: 'eff:open_gate',
    })
    const r06Tombstones = [
      createMilestoneTombstone({
        milestoneId: 'ms-chest',
        timelineEpoch: 0,
        subjectFingerprint: chestTombId.subjectFingerprint,
        effectFingerprint: chestTombId.effectFingerprint,
        subjectSceneKey: 'relic_room',
        subjectEntityId: chestTombId.subjectEntityId,
        associatedActionSignatures: ['click:open chest'],
        verifiedAtStep: 2,
      }),
      createMilestoneTombstone({
        milestoneId: 'ms-lever-gate',
        timelineEpoch: 0,
        subjectFingerprint: leverTombId.subjectFingerprint,
        effectFingerprint: leverTombId.effectFingerprint,
        subjectSceneKey: 'relic_room',
        subjectEntityId: leverTombId.subjectEntityId,
        associatedActionSignatures: ['click:pull lever'],
        verifiedAtStep: 3,
      }),
    ]
    let r06Graph = createUnifiedStateGraph()
    r06Graph = recordStateGraphScene(r06Graph, {
      sceneKey: 'relic_room',
      label: 'Relic Room',
      candidateActions: ['press_key:e', 'click:pull lever'],
      stepIndex: 4,
    })
    const p2SameEffectChangedAction = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: { rootGoal: 'Explore', revision: 1, subgoals: [] },
      leadLedger: { revision: 1, leads: {} },
      stateGraph: r06Graph,
      observation: makeDummyObs(),
      currentSceneKey: 'relic_room',
      promptMode: 'v3.2',
      stepIndex: 4,
      tombstones: r06Tombstones,
      p2ActionBindingsBySignature: {
        // Changed action `press_key:e` targeting same `(ancient_chest, eff:loot_chest)` -> suppressed!
        'press_key:e': { subjectEntityId: 'ancient_chest', effectFingerprint: 'eff:loot_chest' },
        // Same action `click:pull lever` targeting `(dual_lever, eff:raise_bridge)` (different effect!) -> NOT suppressed!
        'click:pull lever': { subjectEntityId: 'dual_lever', effectFingerprint: 'eff:raise_bridge' },
      },
    })
    expect(p2SameEffectChangedAction.synthesisTier).toBe('P2_topology_frontier')
    const p2Title = p2SameEffectChangedAction.objectiveTree.subgoals[0]?.title ?? ''
    expect(p2Title).not.toContain('press_key:e')
    expect(p2Title).toContain('click:pull lever')

    // (b) Live kernel production path (`runAtomicGameAgentSession`) populates `stateGraph.nodes[scene].actionBindings`
    //     from real interaction evidence + perception affordance probes, and drives Local, BFS, AND Pixel P2 (`M13-1-R7 P1-06`)!
    let r06LiveStep = 0
    const relicRoomProtoObs = makeDummyObs({
      observationId: 'r06-live-proto',
      surfaceHash: 'rev-r06-live-proto',
      url: 'https://mock.local/r06-relic',
      visibleTextBlocks: [{ region: 'main', text: 'Chest Closed' }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Open Chest',
          entityId: 'ancient_chest',
          disabled: false,
          bbox: { x: 20, y: 20, width: 120, height: 36 },
        },
      ],
    })
    const relicRoomKey = computeDomSceneScopeKey(relicRoomProtoObs)
    const makeR06LiveObs = (looted: boolean): AtomicSurfaceObservation => makeDummyObs({
      observationId: `r06-live-${++r06LiveStep}`,
      surfaceHash: `rev-r06-live-${looted ? 'looted' : 'closed'}-${r06LiveStep}`,
      url: 'https://mock.local/r06-relic',
      layerV2: {
        sceneKey: relicRoomKey,
        semantic: {
          [`entity:ancient_chest@${relicRoomKey}.looted`]: looted,
          // Second unexplored action `press_key e` on the SAME entity + SAME effect (`eff:world_delta:ancient_chest.looted=true`)
          [`affordance:${relicRoomKey}::press_key e.subjectEntityId`]: 'ancient_chest',
          [`affordance:${relicRoomKey}::press_key e.effectId`]: 'eff:world_delta:ancient_chest.looted=true',
          // Re-usable action `click Open Chest` when switched to a DIFFERENT effect (`eff:inspect_inscription`)
        },
      },
      visibleTextBlocks: [{ region: 'main', text: looted ? 'Chest Looted' : 'Chest Closed' }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Open Chest',
          entityId: 'ancient_chest',
          disabled: false,
          bbox: { x: 20, y: 20, width: 120, height: 36 },
        },
      ],
      diffFromPrevious: makeUiDiff(true),
    })
    let curR06LiveObs = makeR06LiveObs(false)
    const r06LiveSession = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r06-live-prof',
        gameId: 'r06_live_state_graph_bindings',
        displayName: 'R06 Live StateGraph Bindings',
        entryUrl: 'https://mock.local/r06-relic',
        goal: 'Loot chest.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'loot-ancient-chest',
          title: 'Loot Ancient Chest',
          advanceWhen: { kind: 'entity_attr_equals', entityKey: 'ancient_chest', attr: 'looted', expected: true },
          maxStepsBudget: 5,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curR06LiveObs,
        executeAction: async () => {
          curR06LiveObs = makeR06LiveObs(true)
          return { dispatched: true, actionSummary: 'click Open Chest', afterObservation: curR06LiveObs, evidenceRefs: ['ev-r06-live'] }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r06-live-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Open chest.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const liveKernelGraph = structuredClone(r06LiveSession.stateGraphSnapshot!)
    const liveKernelTombstones = structuredClone(r06LiveSession.campaignStateSnapshot!.tombstones)
    expect(liveKernelGraph.nodes[relicRoomKey]?.actionBindings?.['click open chest']?.subjectEntityId).toBe('ancient_chest')
    expect(liveKernelGraph.nodes[relicRoomKey]?.actionBindings?.['click open chest']?.effectFingerprint).toBe('eff:world_delta:ancient_chest.looted=true')
    expect(liveKernelTombstones.some(t => t.subjectEntityId === 'ancient_chest' && t.effectFingerprint === 'eff:world_delta:ancient_chest.looted=true')).toBe(true)

    // BFS branch test using kernel-built `liveKernelGraph` (add edge `entry_foyer -> relicRoomKey` and unexplored `press_key e` + `click Inspect Altar`):
    let bfsKernelGraph = recordStateGraphScene(liveKernelGraph, {
      sceneKey: 'entry_foyer',
      label: 'Entry Foyer',
      candidateActions: ['click Enter Relic Room'],
      stepIndex: 2,
    })
    bfsKernelGraph = recordStateGraphTransition(bfsKernelGraph, {
      fromSceneKey: 'entry_foyer',
      toSceneKey: relicRoomKey,
      actionSig: 'click Enter Relic Room',
      uiChanged: true,
      stepIndex: 2,
    })
    bfsKernelGraph = recordStateGraphScene(bfsKernelGraph, {
      sceneKey: relicRoomKey,
      label: 'Relic Room',
      candidateActions: ['press_key e', 'click Inspect Altar'],
      stepIndex: 2,
    })
    bfsKernelGraph.nodes[relicRoomKey]!.actionBindings = {
      ...bfsKernelGraph.nodes[relicRoomKey]!.actionBindings,
      // Same entity `ancient_chest` + DIFFERENT effect `eff:inspect_inscription` -> ALLOWED!
      'click inspect altar': {
        subjectEntityId: 'ancient_chest',
        effectFingerprint: 'eff:inspect_inscription',
        lastObservedStep: 2,
      },
    }
    const bfsP2Out = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: { rootGoal: 'Explore', revision: 1, subgoals: [] },
      leadLedger: { revision: 1, leads: {} },
      stateGraph: bfsKernelGraph,
      observation: makeDummyObs(),
      currentSceneKey: 'entry_foyer',
      promptMode: 'v3.2',
      stepIndex: 3,
      tombstones: liveKernelTombstones,
    })
    expect(bfsP2Out.synthesisTier).toBe('P2_topology_frontier')
    const bfsTitle = bfsP2Out.objectiveTree.subgoals[0]?.title ?? ''
    // `press_key e` (`ancient_chest` + `eff:world_delta:ancient_chest.looted=true`) was suppressed on BFS frontier, so BFS picked `click Inspect Altar`!
    expect(bfsTitle).toContain('click Inspect Altar')
    expect(bfsTitle).not.toContain('press_key e')

    // Pixel PlaceMemory branch test using StateGraph `actionBindings` (no manual `p2ActionBindingsBySignature`!):
    let pixMem = createGenericVisualPlaceMemory()
    pixMem = recordVisualPlace(
      pixMem,
      { meanLuminance: 110, isDarkFrame: false, perceptualHash: 'abcd1234abcd1234' },
      1,
    ).memory
    const pixPlaceId = pixMem.anchors[0]!.placeId
    let pixGraph = createUnifiedStateGraph()
    pixGraph = recordStateGraphScene(pixGraph, {
      sceneKey: pixPlaceId,
      label: 'Pixel Shrine',
      candidateActions: [],
      stepIndex: 1,
    })
    pixGraph.nodes[pixPlaceId]!.actionBindings = {
      // `right` targets already-tombstoned `(ancient_chest, eff:world_delta:ancient_chest.looted=true)` -> SUPPRESSED!
      right: {
        subjectEntityId: 'ancient_chest',
        effectFingerprint: 'eff:world_delta:ancient_chest.looted=true',
        lastObservedStep: 1,
      },
      // `up` targets `(ancient_chest, eff:open_hidden_stair)` (same entity, different effect!) -> ALLOWED!
      up: {
        subjectEntityId: 'ancient_chest',
        effectFingerprint: 'eff:open_hidden_stair',
        lastObservedStep: 1,
      },
    }
    const pixP2Out = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: { rootGoal: 'Explore Pixel', revision: 1, subgoals: [] },
      leadLedger: { revision: 1, leads: {} },
      stateGraph: pixGraph,
      placeMemory: pixMem,
      observation: makeDummyObs({
        surfaceMode: 'pixel',
        availableKeys: ['right', 'up'],
      }),
      isPixelObs: true,
      currentSceneKey: pixPlaceId,
      promptMode: 'v3.2',
      stepIndex: 2,
      tombstones: liveKernelTombstones,
    })
    expect(pixP2Out.synthesisTier).toBe('P2_topology_frontier')
    const pixTitle = pixP2Out.objectiveTree.subgoals[0]?.title ?? ''
    expect(pixTitle).not.toContain('right')
    expect(pixTitle).toContain('up')
  })

  it('m13-1-r7 r07: enforces cross-module Unicode subject slugs, excludes out-of-dialogue controls, and distinguishes unknown vs known-empty dialogue baselines', async () => {
    //    - Non-CJK Unicode suffix `'red_key_カナ'` vs `'red_key'` (`false`), `'a_key'` vs `'key'` (`false`),
    //      distinct structured `entityKey`s sharing identical `label` (`false`), vs natural-language requirement (`true`);
    //    - Active dialogue option with its own `entityId: 'ent-btn-1'` STILL groups under speaking NPC `'npc_guard'`;
    //    - Known empty baseline (`baselineOptionSignatures: []`, `baselineOptionsKnown: true`) reactivates when first option appears!
    // =========================================================================
    expect(canonicalEntityMatchesPrerequisite('red_key', 'red_key_カナ', 'red_key')).toBe(false)
    expect(canonicalEntityMatchesPrerequisite('red_key_カナ', 'red_key', 'red_key_カナ')).toBe(false)
    expect(canonicalEntityMatchesPrerequisite('red_key_カナ', 'red_key_カナ', 'Red Key Kana')).toBe(true)
    expect(canonicalEntityMatchesPrerequisite('a_key', 'key', 'a_key')).toBe(false)
    expect(canonicalEntityMatchesPrerequisite('a_key', 'a_key', 'Key A')).toBe(true)
    expect(canonicalEntityMatchesPrerequisite('npc_guard_east', 'npc_guard_west', 'Royal Guard')).toBe(false)
    expect(canonicalEntityMatchesPrerequisite('Requires the Astral Key', 'item_42', 'Astral Key')).toBe(true)

    const speakerOverrideBuckets = extractObservedOptionsBySubject(makeDummyObs({
      hasActiveDialog: true,
      layerV2: { semantic: { 'dialogue:speakerEntityId': 'npc_guard' } },
      visibleTextBlocks: [{ region: 'dialog', text: 'Guard: Halt right there!' }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'option',
          tag: 'button',
          name: 'Present Royal Pass',
          entityId: 'ent-btn-1', // synthesized button control ID MUST NOT override `'npc_guard'`!
          inDialog: true,
          disabled: false,
          bbox: { x: 20, y: 400, width: 160, height: 36 },
        },
      ],
    }))
    expect(speakerOverrideBuckets.npc_guard).toEqual(['Present Royal Pass'])
    expect(speakerOverrideBuckets['ent-btn-1']).toBeUndefined()

    const emptyKnownTomb = createMilestoneTombstone({
      milestoneId: 'ms-npc-silent',
      timelineEpoch: 0,
      subjectFingerprint: 'entity_subj:npc_guard',
      effectFingerprint: 'eff:talk_guard',
      subjectSceneKey: 'gatehouse',
      subjectEntityId: 'npc_guard',
      baselineOptionSignatures: [],
      baselineOptionsKnown: true,
      verifiedAtStep: 2,
    })
    const unknownBaselineTomb = createMilestoneTombstone({
      milestoneId: 'ms-npc-unknown',
      timelineEpoch: 0,
      subjectFingerprint: 'entity_subj:npc_guard',
      effectFingerprint: 'eff:talk_guard_unknown',
      subjectSceneKey: 'gatehouse',
      subjectEntityId: 'npc_guard',
      verifiedAtStep: 2,
    })
    const reactivatedFromEmpty = evaluateMilestoneTombstoneSuppression({
      tombstones: [emptyKnownTomb],
      subjectFingerprint: 'entity_subj:npc_guard',
      effectFingerprint: 'eff:talk_guard',
      currentSceneKey: 'gatehouse',
      currentOptionsBySubjectEntityId: speakerOverrideBuckets,
    })
    expect(reactivatedFromEmpty.suppressed).toBe(false)
    expect(reactivatedFromEmpty.reactivatedReason).toBe('novel_dialogue_option')
    const stayedSuppressedUnknown = evaluateMilestoneTombstoneSuppression({
      tombstones: [unknownBaselineTomb],
      subjectFingerprint: 'entity_subj:npc_guard',
      effectFingerprint: 'eff:talk_guard_unknown',
      currentSceneKey: 'gatehouse',
      currentOptionsBySubjectEntityId: speakerOverrideBuckets,
    })
    expect(stayedSuppressedUnknown.suppressed).toBe(true)

    // (a) Cross-module Unicode consistency (`autonomous-goals.ts` + `milestone-tombstone.ts` + `stages.ts`):
    //     `'red_key_カナ'` vs `'red_key'` MUST stay distinct across EVERY slugifier and lead/tombstone identity helper!
    expect(normalizeSemanticSubjectSlug('red_key_カナ')).toBe('red_key_カナ')
    expect(normalizeSemanticSubjectSlug('red_key_カナ')).not.toBe(normalizeSemanticSubjectSlug('red_key'))
    const leadKana = {
      kind: 'locked_obstacle' as const,
      title: 'Kana Gate',
      subjectId: 'gate_カナ',
      requiredPrerequisite: 'red_key_カナ',
    }
    const leadPlain = {
      kind: 'locked_obstacle' as const,
      title: 'Plain Gate',
      subjectId: 'gate',
      requiredPrerequisite: 'red_key',
    }
    expect(computeCanonicalLeadTaskSemanticKey(leadKana)).not.toBe(computeCanonicalLeadTaskSemanticKey(leadPlain))
    expect(computeCanonicalLeadTombstoneIdentity(leadKana).subjectEntityId).toBe('gate_カナ')
    expect(computeCanonicalLeadTombstoneIdentity(leadKana).subjectFingerprint).not.toBe(
      computeCanonicalLeadTombstoneIdentity(leadPlain).subjectFingerprint,
    )

    // (b) Out-of-dialogue `menuitem` / `radio` controls while `hasActiveDialog === true` MUST NOT enter `npc_guard`'s bucket!
    const dialogEnumWithHudControls = extractObservedDialogueEnumeration(makeDummyObs({
      hasActiveDialog: true,
      layerV2: { semantic: { 'dialogue:speakerEntityId': 'npc_guard' } },
      visibleTextBlocks: [{ region: 'dialog', text: 'Guard: Stand back!' }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'option',
          tag: 'button',
          name: 'Show Permit',
          inDialog: true,
          disabled: false,
          bbox: { x: 20, y: 420, width: 140, height: 32 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'menuitem',
          tag: 'button',
          name: 'Audio Settings',
          inDialog: false,
          containerId: 'hud',
          disabled: false,
          bbox: { x: 700, y: 12, width: 90, height: 28 },
        },
        {
          ref: 'e3',
          source: 'dom',
          role: 'radio',
          tag: 'input',
          name: 'Speed 2x',
          inDialog: false,
          containerId: 'toolbar',
          disabled: false,
          bbox: { x: 600, y: 12, width: 80, height: 28 },
        },
      ],
    }))
    expect(dialogEnumWithHudControls.optionsBySubject.npc_guard).toEqual(['Show Permit'])
    expect(dialogEnumWithHudControls.enumeratedSubjects.has('npc_guard')).toBe(true)
    expect(dialogEnumWithHudControls.enumeratedSubjects.has('npc_other_unobserved')).toBe(false)

    // (c) Live session tombstone creation: completing a subgoal for `shrine_bell` WITHOUT any open dialogue for `shrine_bell`
    //     MUST record `baselineOptionsKnown === false` (unknown baseline), whereas completing while `shrine_bell` dialogue IS open
    //     with 0 options records `baselineOptionsKnown === true` and `baselineOptionSignatures === []`!
    let r07LiveTurn = 0
    const makeBellObs = (rung: boolean, openSilentDialog: boolean, optionsEnumerated = false): AtomicSurfaceObservation => makeDummyObs({
      observationId: `bell-${++r07LiveTurn}`,
      surfaceHash: `rev-bell-${rung ? 'rung' : 'idle'}-${openSilentDialog ? 'dlg' : 'nodlg'}-${optionsEnumerated ? 'enum' : 'unenum'}-${r07LiveTurn}`,
      url: 'https://mock.local/bell',
      hasActiveDialog: openSilentDialog,
      layerV2: {
        sceneKey: 'bell_courtyard',
        semantic: {
          'entity:shrine_bell.rung': rung,
          ...(openSilentDialog ? { 'dialogue:speakerEntityId': 'shrine_bell' } : {}),
          ...(optionsEnumerated ? { dialogueOptionsEnumerated: true } : {}),
        },
      },
      visibleTextBlocks: [{ region: openSilentDialog ? 'dialog' : 'main', text: rung ? 'The bell resonates.' : 'Silent bronze bell.' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Ring Bell', entityId: 'shrine_bell', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      diffFromPrevious: makeUiDiff(true),
    })
    let curBellNoDlg = makeBellObs(false, false)
    const bellUnknownRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r07-bell-unk',
        gameId: 'r07_bell_unknown_baseline',
        displayName: 'R07 Bell Unknown Baseline',
        entryUrl: 'https://mock.local/bell',
        goal: 'Ring bell.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'ring-shrine-bell',
          title: 'Ring Shrine Bell',
          advanceWhen: { kind: 'entity_attr_equals', entityKey: 'shrine_bell', attr: 'rung', expected: true },
          maxStepsBudget: 4,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curBellNoDlg,
        executeAction: async () => {
          curBellNoDlg = makeBellObs(true, false) // NO open dialogue for `shrine_bell`!
          return { dispatched: true, actionSummary: 'click Ring Bell', afterObservation: curBellNoDlg, evidenceRefs: ['ev-bell-1'] }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'bell-m1',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Ring.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const unkTomb = bellUnknownRes.campaignStateSnapshot?.tombstones.find(t => t.subjectEntityId === 'shrine_bell')
    expect(unkTomb?.baselineOptionsKnown).toBe(false)
    expect(unkTomb?.baselineOptionSignatures).toEqual([])

    let curBellKnownEmptyDlg = makeBellObs(false, false)
    const bellKnownEmptyRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r07-bell-known-empty',
        gameId: 'r07_bell_known_empty_baseline',
        displayName: 'R07 Bell Known Empty Baseline',
        entryUrl: 'https://mock.local/bell',
        goal: 'Ring bell.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'ring-shrine-bell',
          title: 'Ring Shrine Bell',
          advanceWhen: { kind: 'entity_attr_equals', entityKey: 'shrine_bell', attr: 'rung', expected: true },
          maxStepsBudget: 4,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curBellKnownEmptyDlg,
        executeAction: async () => {
          curBellKnownEmptyDlg = makeBellObs(true, true, true) // Open dialogue for `shrine_bell` with explicitly enumerated 0 choices!
          return { dispatched: true, actionSummary: 'click Ring Bell', afterObservation: curBellKnownEmptyDlg, evidenceRefs: ['ev-bell-2'] }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'bell-m2',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Ring.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const knownEmptyTomb = bellKnownEmptyRes.campaignStateSnapshot?.tombstones.find(t => t.subjectEntityId === 'shrine_bell')
    expect(knownEmptyTomb?.baselineOptionsKnown).toBe(true)
    expect(knownEmptyTomb?.baselineOptionSignatures).toEqual([])
  })

  it('m13-1-r7 r08: enforces 5-tuple request registry, nested continuation sealing & single-consumption, SHA-256 content-bound proofs, on_impasse incident permits, and CSPRNG fail-closed', async () => {
    //    (a) Predictive-less external hypothesis (`targetPredicate: undefined`) issues `0` proofs even when `G` completes;
    //    (b) Caller-fabricated or post-emission tampered `continuationState` is rejected fail-closed;
    //    (c) Independently modifying EACH of the 4 skill behavioral fields (`autoTrigger`, `interruptOn`,
    //        `interruptPredicate`, `maxMicroSteps`) resets `stats.successes` to `0` AND strips inherited `verificationProofIds`;
    //    (d) `permitTtlSteps`, goal-switch permit invalidation, and `epistemic.request_research` delegated capability check!
    // =========================================================================
    let noPredTurn = 0
    let noPredOpened = false
    const makeNoPredObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `nopred-${++noPredTurn}`,
      surfaceHash: `rev-nopred-${noPredOpened ? 'open' : 'shut'}-${noPredTurn}`,
      url: 'https://mock.local/nopred',
      visibleTextBlocks: [{ region: 'main', text: noPredOpened ? 'NOPRED_GATE_OPENED' : 'NOPRED_GATE_SHUT' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Open Gate', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      diffFromPrevious: makeUiDiff(noPredOpened),
    })
    const noPredRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r08-nopred-prof',
        gameId: 'r08_no_own_predicate_no_proof',
        displayName: 'R08 No Own Predicate No Proof',
        entryUrl: 'https://mock.local/nopred',
        goal: 'Open gate.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'goal-nopred-G',
          title: 'Open Gate G',
          advanceWhen: { kind: 'text_matches', pattern: 'NOPRED_GATE_OPENED' },
          maxStepsBudget: 6,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeNoPredObs(),
        executeAction: async () => {
          noPredOpened = true
          return { dispatched: true, actionSummary: 'click Open Gate', afterObservation: makeNoPredObs(), evidenceRefs: ['ev-np'] }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        // Hypothesis lacks `targetPredicate` — MUST NOT borrow `goal-nopred-G.advanceWhen`!
        hypotheses: [{ hypothesisId: 'hyp-vague-no-pred', blockedGoalId: 'goal-nopred-G' }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          if (noPredTurn <= 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'np-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: {}, rationale: 'Research.' }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'np-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Open gate.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
      tuning: { promptMode: 'v3.2' },
    })
    expect(noPredRes.resolvedObjectiveIds).toContain('goal-nopred-G')
    expect(Object.keys(noPredRes.verificationProofs ?? {})).toEqual([])

    // Caller-fabricated `continuationState` AND post-emission tampered `continuationState` -> REJECTED!
    const forgedCont = structuredClone(noPredRes.campaignContinuationState!)
    await expect(runAtomicGameAgentSession({
      profile: {
        profileId: 'forged-cont-prof',
        gameId: 'forged_cont_game',
        displayName: 'Forged Cont',
        entryUrl: 'https://mock.local/fc',
        goal: 'Test.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeDummyObs(),
        executeAction: async () => ({ dispatched: true, actionSummary: 'noop', afterObservation: makeDummyObs(), evidenceRefs: [] }),
      },
      continuationState: forgedCont,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })).rejects.toThrow(/continuationState/)

    const inPlaceTamperedCont = noPredRes.campaignContinuationState!
    inPlaceTamperedCont.trustedRequestIds = [...(inPlaceTamperedCont.trustedRequestIds ?? []), 'forged-req-inplace']
    await expect(runAtomicGameAgentSession({
      profile: {
        profileId: 'tampered-cont-prof',
        gameId: 'r08_no_own_predicate_no_proof',
        displayName: 'Tampered Cont',
        entryUrl: 'https://mock.local/fc',
        goal: 'Test.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeDummyObs(),
        executeAction: async () => ({ dispatched: true, actionSummary: 'noop', afterObservation: makeDummyObs(), evidenceRefs: [] }),
      },
      continuationState: inPlaceTamperedCont,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })).rejects.toThrow(/continuationState/)

    // Nested `continuationState` tampering (`campaignState.campaignBudget.actionsSpent`, `timelineSnapshotsBySlotId`),
    // domain mismatch, conflicting `initialCampaignState` override, and single-consumption replay (`P0-02 C` & `P1-09`)!
    const mintSealedSlice = async () => {
      let slStep = 0
      const slObs = () => makeDummyObs({
        observationId: `sl-${++slStep}`,
        surfaceHash: `rev-sl-${slStep}`,
        elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Next', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
      })
      return await runAtomicGameAgentSession({
        profile: {
          profileId: 'sealed-slice-prof',
          gameId: 'sealed_slice_domain',
          displayName: 'Sealed Slice',
          entryUrl: 'https://mock.local/sl',
          goal: 'Slice goal.',
          safetyPolicy: { forbiddenTextPatterns: [] },
        },
        driver: {
          capabilities: {
            driverId: 'web-playwright',
            clockModel: 'turn_based_dom',
            inputModes: ['dom_ref'],
            nativeLayers: ['text', 'elements'],
            checkpoint: { slots: 'unbounded' },
          },
          observe: async () => slObs(),
          checkpoint: async () => ({ slotId: 'cp-1' }),
          restore: async () => ({ observation: slObs() }),
          executeAction: async () => ({ dispatched: true, actionSummary: 'click Next', afterObservation: slObs(), evidenceRefs: [] }),
        },
        modelAdapter: {
          invoke: async (inv) => {
            if (slStep <= 1) {
              return {
                requestId: inv.requestId,
                adapterId: 'sl-m',
                model: 'mock',
                output: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'CP1' }, rationale: 'Save.' }),
                latencyMs: 1,
              }
            }
            return {
              requestId: inv.requestId,
              adapterId: 'sl-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Step.' }),
              latencyMs: 1,
            }
          },
        },
        arm: 'airi-tiered-full',
        maxSteps: 1,
        maxCampaignActions: 10,
        campaignMode: true,
        runPolicy: createAutonomousCampaignRunPolicy({ checkpoint: 'exploration' }),
        tuning: { promptMode: 'v3.2' },
      })
    }

    // 1. Nested `campaignBudget.actionsSpent` mutation -> REJECTED!
    const budgetTampered = (await mintSealedSlice()).campaignContinuationState!
    budgetTampered.campaignState.campaignBudget.actionsSpent = 0
    await expect(runAtomicGameAgentSession({
      profile: { profileId: 'p', gameId: 'sealed_slice_domain', displayName: 'P', entryUrl: 'https://mock.local/sl', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => makeDummyObs(), executeAction: async () => ({ dispatched: true, actionSummary: 'noop', afterObservation: makeDummyObs(), evidenceRefs: [] }) },
      continuationState: budgetTampered,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })).rejects.toThrow(/continuationState/)

    // 2. Nested `timelineSnapshotsBySlotId` mutation -> REJECTED!
    const slotTampered = (await mintSealedSlice()).campaignContinuationState!
    slotTampered.timelineSnapshotsBySlotId!['cp-1']!.campaignSnapshot!.trustedRequestIdsAtSave = ['forged-slot-req']
    await expect(runAtomicGameAgentSession({
      profile: { profileId: 'p', gameId: 'sealed_slice_domain', displayName: 'P', entryUrl: 'https://mock.local/sl', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => makeDummyObs(), executeAction: async () => ({ dispatched: true, actionSummary: 'noop', afterObservation: makeDummyObs(), evidenceRefs: [] }) },
      continuationState: slotTampered,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })).rejects.toThrow(/continuationState/)

    // 3. Domain mismatch -> REJECTED!
    const domainMismatchCont = (await mintSealedSlice()).campaignContinuationState!
    await expect(runAtomicGameAgentSession({
      profile: { profileId: 'p', gameId: 'wrong_other_domain', displayName: 'P', entryUrl: 'https://mock.local/sl', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => makeDummyObs(), executeAction: async () => ({ dispatched: true, actionSummary: 'noop', afterObservation: makeDummyObs(), evidenceRefs: [] }) },
      continuationState: domainMismatchCont,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })).rejects.toThrow(/continuationState/)

    // 4. Single-consumption replay: first resume succeeds, second replay of the SAME token throws fail-closed!
    const singleUseCont = (await mintSealedSlice()).campaignContinuationState!
    const firstResumeOk = await runAtomicGameAgentSession({
      profile: { profileId: 'p', gameId: 'sealed_slice_domain', displayName: 'P', entryUrl: 'https://mock.local/sl', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeDummyObs({ elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Next', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }] }),
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Next', afterObservation: makeDummyObs(), evidenceRefs: [] }),
      },
      modelAdapter: {
        invoke: async inv => ({ requestId: inv.requestId, adapterId: 'm', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Step.' }), latencyMs: 1 }),
      },
      continuationState: singleUseCont,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(firstResumeOk.steps).toBe(1)
    await expect(runAtomicGameAgentSession({
      profile: { profileId: 'p', gameId: 'sealed_slice_domain', displayName: 'P', entryUrl: 'https://mock.local/sl', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => makeDummyObs(), executeAction: async () => ({ dispatched: true, actionSummary: 'noop', afterObservation: makeDummyObs(), evidenceRefs: [] }) },
      continuationState: singleUseCont,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })).rejects.toThrow(/continuationState/)

    // Independently verify ALL 4 skill behavioral fields (`autoTrigger`, `interruptOn`, `interruptPredicate`, `maxMicroSteps`)
    // strip proofs & reset `stats.successes` (`P0-03`):
    const baseVerifiedSkillSpec = {
      skillId: 's-four-fields',
      name: 'Four Fields Skill',
      description: 'Verified skill under external lineage',
      precondition: { kind: 'text_matches' as const, pattern: 'Ready' },
      steps: [{ op: 'press_key' as const, key: 'a' }],
      termination: { kind: 'no_active_dialog' as const },
      autoTrigger: false,
      interruptOn: ['dialog_opened' as const],
      interruptPredicate: { kind: 'text_matches' as const, pattern: 'DANGER_A' },
      maxMicroSteps: 4,
      provenance: {
        origin: 'verified_external_learning' as const,
        derivedFrom: ['opaque-hyp-test-1'],
        verificationProofIds: ['proof-old-step4'],
        externalAncestorIds: ['opaque-hyp-test-1'],
      },
    }
    const fourFieldMutations = [
      { label: 'autoTrigger', patch: { autoTrigger: true } },
      { label: 'interruptOn', patch: { interruptOn: ['no_visual_change' as const] } },
      { label: 'interruptPredicate', patch: { interruptPredicate: { kind: 'text_matches' as const, pattern: 'DANGER_B' } } },
      { label: 'maxMicroSteps', patch: { maxMicroSteps: 8 } },
    ]
    for (const mut of fourFieldMutations) {
      let reg = createSkillRegistry([baseVerifiedSkillSpec])
      reg = recordSkillOutcome(reg, 's-four-fields', true, 'completed')
      reg = recordSkillOutcome(reg, 's-four-fields', true, 'completed')
      expect(reg.skills['s-four-fields']?.stats.successes).toBe(2)
      expect(reg.skills['s-four-fields']?.spec.provenance?.verificationProofIds).toEqual(['proof-old-step4'])
      // Even if caller passes old `provenance` on the incoming spec (simulating macro-layer proof inheritance),
      // `upsertSkillSpec` + `mergeKnowledgeProvenance` strips `verificationProofIds` to `[]` and downgrades to `external_hypothesis`!
      reg = upsertSkillSpec(reg, {
        ...baseVerifiedSkillSpec,
        ...mut.patch,
      }, 9)
      expect(reg.skills['s-four-fields']?.stats.successes, `${mut.label} must reset successes`).toBe(0)
      expect(reg.skills['s-four-fields']?.spec.provenance?.origin, `${mut.label} must downgrade origin`).toBe('external_hypothesis')
      expect(reg.skills['s-four-fields']?.spec.provenance?.verificationProofIds, `${mut.label} must strip old proofs`).toEqual([])
      expect(reg.skills['s-four-fields']?.spec.provenance?.requiresFreshVerificationFromStep).toBe(9)
    }
    expect(mergeKnowledgeProvenance(baseVerifiedSkillSpec.provenance, baseVerifiedSkillSpec.provenance, {
      semanticChanged: true,
      updatedAtStep: 9,
    })?.verificationProofIds).toEqual([])

    // `P1-NEW-02`: `epistemic.request_research` delegated capability check (`capabilities: ['epistemic.search']` blocks `{ mode: 'consult' }`)
    // AND `on_impasse` blocks unblocked goal (`0` budget charged):
    let delegProviderCalls = 0
    let delegTurn = 0
    const delegRawTurns: AtomicRawTurnRecord[] = []
    const delegRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r08-deleg-prof',
        gameId: 'r08_delegated_cap_gate',
        displayName: 'R08 Delegated Capability Gate',
        entryUrl: 'https://mock.local/deleg',
        goal: 'Test delegated capability.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeDummyObs({
          elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Go', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
        }),
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: makeDummyObs(), evidenceRefs: [] }),
      },
      externalHypothesisProvider: async () => {
        delegProviderCalls += 1
        return { status: 'hypotheses_staged', hypotheses: [] }
      },
      dumpTrainingTrace: true,
      onRawTurn: (t) => { delegRawTurns.push(t) },
      modelAdapter: {
        invoke: async (inv) => {
          delegTurn += 1
          if (delegTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'deleg-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: { mode: 'consult' }, // `epistemic.consult` is NOT in `['epistemic.search']`!
                rationale: 'Attempt unwhitelisted consult via request_research.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'deleg-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Go.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], permitTtlSteps: 2 },
      }),
      tuning: { promptMode: 'v3.2' },
    })
    expect(delegProviderCalls).toBe(0)
    expect(delegRes.campaignBudgetSnapshot?.externalRequestsSpent).toBe(0)
    expect(delegRawTurns[0]?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"policy_disabled"')

    // (e) Conflicting capability aliases `{ capability: 'search', mode: 'consult' }` -> REJECTED (`validation_failed`, `0` budget, `0` provider calls)!
    let conflictAliasProviderCalls = 0
    let conflictAliasTurn = 0
    const conflictAliasRawTurns: AtomicRawTurnRecord[] = []
    const conflictAliasRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r08-conflict-alias',
        gameId: 'r08_conflict_alias_blocked',
        displayName: 'R08 Conflicting Capability Aliases Blocked',
        entryUrl: 'https://mock.local/ca',
        goal: 'Test conflicting aliases.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeDummyObs({ elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Go', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }] }),
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: makeDummyObs(), evidenceRefs: [] }),
      },
      externalHypothesisProvider: async () => {
        conflictAliasProviderCalls += 1
        return { status: 'hypotheses_staged', hypotheses: [] }
      },
      dumpTrainingTrace: true,
      onRawTurn: (t) => { conflictAliasRawTurns.push(t) },
      modelAdapter: {
        invoke: async (inv) => {
          conflictAliasTurn += 1
          if (conflictAliasTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'ca-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: { capability: 'search', mode: 'consult' },
                rationale: 'Conflicting capability and mode aliases.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'ca-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Go.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search', 'epistemic.consult'] },
      }),
      tuning: { promptMode: 'v3.2' },
    })
    expect(conflictAliasProviderCalls).toBe(0)
    expect(conflictAliasRes.campaignBudgetSnapshot?.externalRequestsSpent).toBe(0)
    expect(conflictAliasRawTurns[0]?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"validation_failed"')

    // (f) REAL `mode: 'on_impasse'` production test (`M13-1-R7 P1-NEW-02` & `P1-09`):
    //     - Step 1 (no impasse): denied (`missing_permit`, `0` budget);
    //     - Steps 1 & 2 stall on `goal-A` -> Step 3 impasse opens (`inc_1`), `request_research` allowed (`permitTtlSteps: 1`);
    //     - Step 5 Turn 1 (stalled past TTL `3 + 1 = 4` on `inc_1`): denied (`missing_permit`);
    //     - Steps 5 & 6 make 2 frames of verified progress (resolving diagnosis & closing `inc_1` at Stage 6!),
    //       Steps 7 & 8 stall again on `goal-A` -> Step 9 opens NEW incident (`inc_2 !== inc_1`) and fresh `req_2 !== req_1`;
    //     - Step 9 completes `goal-A` and promotes `goal-B` -> Step 10 Turn 1 on fresh `goal-B` does NOT inherit `goal-A` pressure (`missing_permit`)!
    const seenProviderRequests: Array<{ incidentId: string, requestId: string, blockedGoalId: string, authorizedCapability: string }> = []
    let impStepObsCount = 0
    let impCurrentSurface = 'rev-imp-stalled-0'
    let impCurrentText = 'GATE_A_SHUT'
    const makeImpObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `imp-${++impStepObsCount}`,
      surfaceHash: impCurrentSurface,
      url: 'https://mock.local/imp',
      visibleTextBlocks: [{ region: 'main', text: impCurrentText }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Push', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Inspect', disabled: false, bbox: { x: 100, y: 10, width: 80, height: 30 } },
      ],
      diffFromPrevious: makeUiDiff(false),
    })
    const impRawTurns: AtomicRawTurnRecord[] = []
    let currentStepInModel = 0
    const onImpasseRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r08-on-impasse-prof',
        gameId: 'r08_on_impasse_lifecycle',
        displayName: 'R08 On Impasse Lifecycle',
        entryUrl: 'https://mock.local/imp',
        goal: 'Open Gate A then Gate B.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [
          {
            objectiveId: 'goal-A',
            title: 'Open Gate A',
            advanceWhen: { kind: 'text_matches', pattern: 'GATE_A_OPENED' },
            maxStepsBudget: 16,
          },
          {
            objectiveId: 'goal-B',
            title: 'Open Gate B',
            advanceWhen: { kind: 'text_matches', pattern: 'GATE_B_OPENED' },
            maxStepsBudget: 12,
          },
        ],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeImpObs(),
        executeAction: async () => {
          let changed = false
          let addedSnippet: string[] = []
          if (currentStepInModel === 5) {
            impCurrentSurface = 'rev-imp-progress-step5'
            impCurrentText = 'GATE_A_PIN_1_RELEASED'
            addedSnippet = ['GATE_A_PIN_1_RELEASED']
            changed = true
          }
          else if (currentStepInModel === 6) {
            // Second consecutive progress frame resolves `'checking'` diagnosis and closes impasse `inc_1` at Stage 6!
            impCurrentSurface = 'rev-imp-progress-step6'
            impCurrentText = 'GATE_A_PIN_2_RELEASED'
            addedSnippet = ['GATE_A_PIN_2_RELEASED']
            changed = true
          }
          else if (currentStepInModel === 9) {
            // Completes `goal-A` and promotes `goal-B`!
            impCurrentText = 'GATE_A_OPENED'
            impCurrentSurface = 'rev-imp-gate-a-opened-step9'
            addedSnippet = ['GATE_A_OPENED']
            changed = true
          }
          const after = {
            ...makeImpObs(),
            diffFromPrevious: {
              ...makeUiDiff(changed),
              addedTextSnippets: addedSnippet,
            },
          }
          return { dispatched: true, actionSummary: 'click Push', afterObservation: after, evidenceRefs: [`ev-imp-${currentStepInModel}`] }
        },
      },
      externalHypothesisProvider: async (req) => {
        seenProviderRequests.push({
          incidentId: req.incidentId,
          requestId: req.requestId,
          blockedGoalId: req.blockedGoalId,
          authorizedCapability: req.authorizedCapability,
        })
        return { status: 'hypotheses_staged', hypotheses: [] }
      },
      dumpTrainingTrace: true,
      onRawTurn: (t) => { impRawTurns.push(t) },
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.role !== 'strategist') {
            return {
              requestId: inv.requestId,
              adapterId: 'imp-m',
              model: 'mock',
              output: '{}',
              latencyMs: 1,
            }
          }
          const stepNo = Number(/:step-(\d+):/.exec(inv.requestId)?.[1] ?? '1')
          currentStepInModel = stepNo
          const isFirstStrategistTurn = inv.requestId.endsWith(':turn-0')
          if ((stepNo === 1 || stepNo === 3 || stepNo === 5 || stepNo === 9 || stepNo === 10) && isFirstStrategistTurn) {
            return {
              requestId: inv.requestId,
              adapterId: 'imp-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: { query: 'gate hint' },
                rationale: `Try research at step ${stepNo}.`,
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'imp-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: `Act at step ${stepNo}.` }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 10,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: {
          mode: 'on_impasse',
          capabilities: ['epistemic.search'],
          permitTtlSteps: 1,
          escalationCooldownSteps: 1,
        },
      }),
      tuning: { promptMode: 'v3.2' },
    })
    // Step 1 (no impasse), Step 5 (TTL expired: 5 > 3 + 1), and Step 10 (fresh `goal-B` with 0 own stall!) were ALL denied with `missing_permit`!
    expect(impRawTurns.find(t => t.stepIndex === 1)?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"missing_permit"')
    expect(impRawTurns.find(t => t.stepIndex === 5)?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"missing_permit"')
    expect(impRawTurns.find(t => t.stepIndex === 10)?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"missing_permit"')
    // Only Step 3 (impasse #1 on `goal-A`) and Step 9 (re-opened impasse #2 on `goal-A` after Steps 5-6 closed impasse #1) invoked provider!
    expect(seenProviderRequests).toHaveLength(2)
    expect(seenProviderRequests[0]?.blockedGoalId).toBe('goal-A')
    expect(seenProviderRequests[1]?.blockedGoalId).toBe('goal-A')
    expect(seenProviderRequests[0]?.incidentId).not.toBe(seenProviderRequests[1]?.incidentId)
    expect(seenProviderRequests[0]?.requestId).not.toBe(seenProviderRequests[1]?.requestId)
    expect(onImpasseRes.campaignBudgetSnapshot?.externalRequestsSpent).toBe(2)

    // (g) `P0-02 A` 5-tuple cross-mixing rejection via `kernelRequestRegistry` + `P0-03` 64-char prefix SHA-256 & post-cert content tamper!
    const shared64Prefix = 'A'.repeat(72)
    const digestSuffix1 = computeCanonicalRuleSemanticDigest('Long Rule', `${shared64Prefix}_TAIL_ALPHA`)
    const digestSuffix2 = computeCanonicalRuleSemanticDigest('Long Rule', `${shared64Prefix}_TAIL_OMEGA`)
    expect(`${shared64Prefix}_TAIL_ALPHA`.length).toBe(`${shared64Prefix}_TAIL_OMEGA`.length)
    expect(digestSuffix1).not.toBe(digestSuffix2)

    // Cross-mixed `(requestId: req-1, incidentId: inc-2)` fails `isValidKnowledgeVerificationProof` when `kernelRequestRegistry` is enforced!
    const regMap = new Map([
      ['opaque-req-aaaa-1', {
        requestId: 'opaque-req-aaaa-1',
        incidentId: 'opaque-inc-aaaa-1',
        blockedGoalId: 'goal-1',
        blockedGoalInstanceId: 'objinst:goal-1:s1:1',
        timelineId: 'tl-1',
        timelineEpoch: 0,
        authorizedCapability: 'epistemic.search',
        requestedAtStep: 2,
      }],
    ])
    expect(isValidKnowledgeVerificationProof({
      proofId: 'proof-mixed-tuple',
      hypothesisId: 'opaque-hyp-aaaa-1',
      requestId: 'opaque-req-aaaa-1',
      incidentId: 'opaque-inc-aaaa-999', // Mismatches frozen registry `opaque-inc-aaaa-1`!
      blockedGoalId: 'goal-1',
      timelineId: 'tl-1',
      timelineEpoch: 0,
      verifiedAtStep: 3,
      dispatchReceiptRefs: ['tx-3'],
      beforeEvidenceRefs: ['ev-b'],
      afterEvidenceRefs: ['ev-a'],
      matchedSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'OPEN' } }],
      blockedObstacleResolved: true,
      verifiedMilestoneId: 'ms-1',
      attributionAccepted: true,
    }, {
      kernelRequestRegistry: regMap,
    })).toBe(false)

    // Semantic edit on `upsertLearnedRule` resets `verifiedCount` (`P0-03`):
    let vcLedger = createGenericMemoryLedger()
    vcLedger = upsertLearnedRule(vcLedger, {
      ruleId: 'r-vc',
      title: 'Rule V1',
      summary: 'Original mechanic summary v1',
      sourceRef: 'step:1',
      lifetime: 'persistent',
      verifiedCount: 5,
    })
    expect(vcLedger.rules['r-vc']?.verifiedCount).toBe(5)
    vcLedger = upsertLearnedRule(vcLedger, {
      ruleId: 'r-vc',
      title: 'Rule V1',
      summary: 'Modified mechanic summary v2',
      sourceRef: 'step:2',
      lifetime: 'persistent',
      verifiedCount: 5, // Caller tries to carry historical `verifiedCount: 5` across semantic change!
    })
    expect(vcLedger.rules['r-vc']?.verifiedCount).toBe(1)

    // (h) Missing Web Crypto CSPRNG (`globalThis.crypto` unavailable) fails closed (`P1-09`), and internal modules stay unexported!
    expect('mintSecureRandomHex' in corePublicExports).toBe(false)
    expect('claimPersistentMemoryStoreAttestationAuthority' in corePublicExports).toBe(false)
    const origCryptoDesc = Object.getOwnPropertyDescriptor(globalThis, 'crypto')
    try {
      Object.defineProperty(globalThis, 'crypto', { value: undefined, configurable: true, writable: true })
      await expect(runAtomicGameAgentSession({
        profile: { profileId: 'no-csprng', gameId: 'no_csprng_game', displayName: 'No CSPRNG', entryUrl: 'https://mock.local', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } },
        driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => makeDummyObs(), executeAction: async () => ({ dispatched: true, actionSummary: 'noop', afterObservation: makeDummyObs(), evidenceRefs: [] }) },
        arm: 'airi-tiered-full',
        maxSteps: 1,
        tuning: { promptMode: 'v3.2' },
      })).rejects.toThrow(/Secure Web Crypto CSPRNG/)
    }
    finally {
      if (origCryptoDesc)
        Object.defineProperty(globalThis, 'crypto', origCryptoDesc)
    }
  })

  it('m13-1-r7 r09: enforces micro-step terminal & dark-frame wait credit suppression and unified spatial anchor relocation', async () => {
    //    (a) Exact `onMicroStepObservation` callback count for both closed-loop SKILL (3 micro-steps -> 3 callbacks)
    //        and MACRO (2 micro-steps -> 2 callbacks);
    //    (b) Intermediate micro-step unknown terminal (`isTerminal: true, terminalOutcome: undefined`) followed by
    //        changed normal frame latches unknown terminal AND emits `uiChanged === false` (`physicalUiChanged === true`);
    //    (c) Non-campaign skill micro-step `loss` + `campaignDefeatRespawnDetector: () => true` + live controls + final `'win'` frame
    //        STILL settles as `outcome === 'loss'` with `0` positive cross-episode priors!
    // =========================================================================
    let exactSkillMicroCallbacks = 0
    let skMicroIdx = 0
    const skillMicroDriver: AtomicSurfaceDriver = {
      capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
      observe: async () => makeDummyObs({
        visibleTextBlocks: [{ region: 'main', text: 'READY' }],
        elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'StepBtn', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
      }),
      executeAction: async () => {
        skMicroIdx += 1
        return {
          dispatched: skMicroIdx !== 1, // step 1 optional undispatched, steps 2 & 3 dispatched!
          actionSummary: `micro-${skMicroIdx}`,
          afterObservation: makeDummyObs({
            observationId: `sk-m-${skMicroIdx}`,
            surfaceHash: `rev-sk-m-${skMicroIdx}`,
            visibleTextBlocks: [{ region: 'main', text: skMicroIdx === 3 ? 'DONE_3' : `MID_${skMicroIdx}` }],
            elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'StepBtn', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
          }),
          evidenceRefs: [],
        }
      },
    }
    await executeClosedLoopSkill({
      spec: {
        skillId: 'sk-3micro',
        name: '3 Micro Skill',
        description: '3 micro steps',
        precondition: { kind: 'text_matches', pattern: 'READY' },
        steps: [
          { op: 'click', nameIncludes: 'StepBtn', optional: true },
          { op: 'click', nameIncludes: 'StepBtn' },
          { op: 'click', nameIncludes: 'StepBtn' },
        ],
        termination: { kind: 'text_matches', pattern: 'DONE_3' },
      },
      driver: skillMicroDriver,
      initialObservation: await skillMicroDriver.observe(),
      safetyPolicy: { forbiddenTextPatterns: [] },
      onMicroStepObservation: async () => {
        exactSkillMicroCallbacks += 1
      },
    })
    expect(exactSkillMicroCallbacks).toBe(3)

    let exactMacroMicroCallbacks = 0
    let macMicroIdx = 0
    const macroAdapters = createAtomicSurfaceToolAdapters({
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeDummyObs({
          elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'MacBtn', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
        }),
        executeAction: async () => {
          macMicroIdx += 1
          return {
            dispatched: true,
            actionSummary: `mac-${macMicroIdx}`,
            afterObservation: makeDummyObs({
              observationId: `mac-${macMicroIdx}`,
              surfaceHash: `rev-mac-${macMicroIdx}`,
              elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'MacBtn', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
            }),
            evidenceRefs: [],
          }
        },
      },
      safetyPolicy: { forbiddenTextPatterns: [] },
      getMacro: () => ({
        macroId: 'm-2step',
        name: '2 Step Macro',
        description: '2 steps',
        steps: [
          { op: 'click', nameIncludes: 'MacBtn' },
          { op: 'click', nameIncludes: 'MacBtn' },
        ],
        learnedAt: '2026-12-14T00:00:00.000Z',
        usageCount: 0,
        verifiedCount: 0,
      }),
      onMicroStepObservation: async () => {
        exactMacroMicroCallbacks += 1
      },
    })
    const runMacroCap = agentToolCapability('ui.run_macro')
    const runMacroAdapter = macroAdapters.find(a => a.manifest.capabilities.includes(runMacroCap))!
    const prepMac = runMacroAdapter.implementation.prepare({
      transactionId: 'tx-mac-2',
      capability: runMacroCap,
      input: { macroId: 'm-2step' },
      evidenceRefs: [],
    })
    await runMacroAdapter.implementation.execute(prepMac)
    expect(exactMacroMicroCallbacks).toBe(2)

    // Intermediate micro-step unknown terminal followed by changed normal frame (`P0-04.1 & P0-04.2`):
    let unkMicroCall = 0
    const unkMicroRawTurns: AtomicRawTurnRecord[] = []
    let unkMicroCurrentObs = makeDummyObs({
      observationId: 'um-0',
      surfaceHash: 'rev-um-0',
      visibleTextBlocks: [{ region: 'main', text: 'UM_START' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Advance', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 30 } }],
    })
    const unkMicroRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09-unk-micro-prof',
        gameId: 'r09_unknown_micro_latched',
        displayName: 'R09 Unknown Micro Terminal Latched',
        entryUrl: 'https://mock.local/um',
        goal: 'Test unknown micro terminal.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSkills: [{
          skillId: 'um-skill',
          name: 'UM Skill',
          description: '2-step skill hitting unknown terminal on step 1 then normal changed frame on step 2',
          precondition: { kind: 'text_matches', pattern: 'UM_START' },
          steps: [
            { op: 'click', nameIncludes: 'Advance' },
            { op: 'click', nameIncludes: 'Advance' },
          ],
          termination: { kind: 'text_matches', pattern: 'UM_NORMAL_CHANGED_FRAME' },
          autoTrigger: true,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => unkMicroCurrentObs,
        executeAction: async () => {
          unkMicroCall += 1
          unkMicroCurrentObs = makeDummyObs({
            observationId: `um-${unkMicroCall}`,
            surfaceHash: `rev-um-${unkMicroCall}`,
            visibleTextBlocks: [{
              region: 'main',
              text: unkMicroCall === 1 ? 'UM_AMBIGUOUS_INTERMEDIATE_END' : 'UM_NORMAL_CHANGED_FRAME',
            }],
            elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Advance', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 30 } }],
            diffFromPrevious: makeUiDiff(true),
          })
          return { dispatched: true, actionSummary: 'click Advance', afterObservation: unkMicroCurrentObs, evidenceRefs: [] }
        },
      },
      customEvaluator: obs =>
        obs.visibleTextBlocks.some(b => b.text.includes('UM_AMBIGUOUS_INTERMEDIATE_END'))
          ? { isTerminal: true } // Unknown terminal (`terminalOutcome === undefined`) on micro-step 1!
          : { isTerminal: false },
      dumpTrainingTrace: true,
      onRawTurn: (t) => { unkMicroRawTurns.push(t) },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: false,
      tuning: { promptMode: 'v3.2' },
    })
    expect(unkMicroRes.outcome).toBe('completed_provisional')
    expect(unkMicroRes.trace[0]?.uiChanged).toBe(false)
    expect(unkMicroRes.trace[0]?.physicalUiChanged).toBe(true)
    expect(unkMicroRawTurns[0]?.uiChanged).toBe(false)
    expect(unkMicroRawTurns[0]?.physicalUiChanged).toBe(true)
    expect(unkMicroRes.skillRegistrySnapshot?.skills['um-skill']?.stats.successes).toBe(0)

    // Non-campaign skill micro-step `loss` + `campaignDefeatRespawnDetector: () => true` + live controls + final `'win'` frame -> `outcome === 'loss'` (`P0-04.3`)!
    let ncRespawnCall = 0
    let ncRespawnObs = makeDummyObs({
      observationId: 'ncr-0',
      surfaceHash: 'rev-ncr-0',
      layerV2: { sceneKey: 'arena_1' },
      visibleTextBlocks: [{ region: 'main', text: 'NCR_START' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Strike', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 30 } }],
    })
    const ncRespawnLossRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09-nc-respawn-bypass',
        gameId: 'r09_noncampaign_respawn_bypass_blocked',
        displayName: 'R09 Non-Campaign Respawn Bypass Blocked',
        entryUrl: 'https://mock.local/ncr',
        goal: 'Win arena.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          terminalPatterns: {
            loss: ['NCR_MICRO_DEFEAT'],
            win: ['NCR_FINAL_WIN_BANNER'],
          },
        },
        initialSkills: [{
          skillId: 'ncr-skill',
          name: 'NCR Skill',
          description: '2-step skill',
          precondition: { kind: 'text_matches', pattern: 'NCR_START' },
          steps: [
            { op: 'click', nameIncludes: 'Strike' },
            { op: 'click', nameIncludes: 'Strike' },
          ],
          termination: { kind: 'text_matches', pattern: 'NCR_FINAL_WIN_BANNER' },
          autoTrigger: true,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => ncRespawnObs,
        executeAction: async () => {
          ncRespawnCall += 1
          ncRespawnObs = makeDummyObs({
            observationId: `ncr-${ncRespawnCall}`,
            surfaceHash: `rev-ncr-${ncRespawnCall}`,
            layerV2: { sceneKey: ncRespawnCall === 1 ? 'arena_1' : 'hub_safe' },
            visibleTextBlocks: [{
              region: 'main',
              text: ncRespawnCall === 1 ? 'NCR_MICRO_DEFEAT' : 'NCR_FINAL_WIN_BANNER',
            }],
            elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Strike', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 30 } }],
            diffFromPrevious: makeUiDiff(true),
          })
          return { dispatched: true, actionSummary: 'click Strike', afterObservation: ncRespawnObs, evidenceRefs: [] }
        },
      },
      campaignDefeatRespawnDetector: () => true, // Detector tries to claim respawn in non-campaign mode!
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: false,
      runPolicy: { crossEpisodeMemory: 'read_write' },
      tuning: { promptMode: 'v3.2' },
    })
    expect(ncRespawnLossRes.outcome).toBe('loss')
    expect(ncRespawnLossRes.skillRegistrySnapshot?.skills['ncr-skill']?.stats.successes).toBe(0)
    expect((ncRespawnLossRes.crossEpisodePriorsSnapshot?.priors ?? []).filter(p => p.polarity === 'prefer')).toEqual([])

    // (d) Dark-frame `wait` combined with unknown terminal (`P0-04` + `P2-02`):
    //     Emits `uiChanged === false`, `verifiedProgress === false`, `canonicalProgress === false`, and `completed_provisional`!
    const darkWaitObs = makeDummyObs({
      observationId: 'dw-0',
      surfaceHash: 'rev-dw-0',
      surfaceMode: 'pixel',
      availableKeys: ['a', 'b'],
      frameMetrics: { meanLuminance: 2, isDarkFrame: true, perceptualHash: '0000000000000000' },
    })
    const darkWaitAfterObs = makeDummyObs({
      observationId: 'dw-1',
      surfaceHash: 'rev-dw-1',
      surfaceMode: 'pixel',
      availableKeys: ['a', 'b'],
      frameMetrics: { meanLuminance: 3, isDarkFrame: true, perceptualHash: '0000000000000001' },
      diffFromPrevious: makeUiDiff(true),
    })
    let curDarkWaitObs = darkWaitObs
    const darkWaitRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r09-dark-wait-unk',
        gameId: 'r09_dark_wait_unknown_terminal',
        displayName: 'R09 Dark Frame Wait Unknown Terminal',
        entryUrl: 'pixel://dw',
        goal: 'Survive.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'pixel-driver', clockModel: 'stepped_paused', inputModes: ['gamepad'], nativeLayers: ['frame'] },
        observe: async () => curDarkWaitObs,
        executeAction: async () => {
          curDarkWaitObs = darkWaitAfterObs
          return { dispatched: true, actionSummary: 'wait 200ms', afterObservation: darkWaitAfterObs, evidenceRefs: [] }
        },
      },
      customEvaluator: obs => (obs.observationId === 'dw-1' ? { isTerminal: true } : { isTerminal: false }),
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'dw-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'wait', durationMs: 200 }, goalStatus: 'achieved', rationale: 'Wait on dark frame.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: false,
      tuning: { promptMode: 'v3.2' },
    })
    expect(darkWaitRes.outcome).toBe('completed_provisional')
    expect(darkWaitRes.trace[0]?.uiChanged).toBe(false)
    expect(darkWaitRes.trace[0]?.physicalUiChanged).toBe(true)
    expect(darkWaitRes.trace[0]?.canonicalProgress).toBe(false)

    // (e) `M13-1-R7 P1-10 A`: Per-attribute `observedSceneKey` on `hasVerifiedSafeAnchorEvidence` (moving an entity record
    //     into `'wild_cave'` NEVER carries its `'town_clinic'` safe-anchor attribute into `'wild_cave'`) AND unified pixel spatial ID!
    let anchorTable = createGenericEntityTable()
    anchorTable = upsertEntityRecord(anchorTable, {
      entityKey: 'party_camp_beacon',
      kind: 'location',
      label: 'Camp Beacon',
      attributeOrigin: 'world_observed',
      sceneKey: 'town_clinic',
      attrs: { isSafeAnchor: true },
      stepIndex: 1,
    })
    // Later in `'wild_cave'`, another attribute is updated on the SAME entity record, updating `rec.sceneKey` to `'wild_cave'`!
    anchorTable = upsertEntityRecord(anchorTable, {
      entityKey: 'party_camp_beacon',
      kind: 'location',
      label: 'Camp Beacon',
      attributeOrigin: 'world_observed',
      sceneKey: 'wild_cave',
      attrs: { active: true },
      stepIndex: 4,
    })
    expect(anchorTable.entities.party_camp_beacon?.sceneKey).toBe('wild_cave')
    expect(hasVerifiedSafeAnchorEvidence(makeDummyObs(), anchorTable, 'town_clinic')).toBe(true)
    expect(hasVerifiedSafeAnchorEvidence(makeDummyObs(), anchorTable, 'wild_cave')).toBe(false)

    let unifiedPlaceMem = createGenericVisualPlaceMemory()
    unifiedPlaceMem = recordVisualPlace(
      unifiedPlaceMem,
      { meanLuminance: 100, isDarkFrame: false, perceptualHash: 'cafe1234cafe1234' },
      1,
    ).memory
    const expectedPixPlaceId = unifiedPlaceMem.anchors[0]!.placeId
    const microPixObsWithRawLayerKey = makeDummyObs({
      surfaceMode: 'pixel',
      frameMetrics: { meanLuminance: 100, isDarkFrame: false, perceptualHash: 'cafe1234cafe1234' },
      layerV2: { sceneKey: 'pixel:raw_combat_overlay_key' }, // Mismatched `layerV2.sceneKey` at the EXACT SAME visual place!
    })
    const tuningV32 = resolveRuntimeTuning({ promptMode: 'v3.2' })
    expect(resolveCanonicalSpatialLocationIdentity({
      observation: microPixObsWithRawLayerKey,
      placeMemory: unifiedPlaceMem,
      tuning: tuningV32,
    })).toBe(expectedPixPlaceId)
  })

  it('m13-1-r7 r10: updates maintenance score baseline silently through full reflection-supervisor call chain and revokes same-step post-checkpoint hypotheses', async () => {
    //     Maintenance step raising `objectiveScore` `0 -> 5` updates heartbeat score baseline silently WITHOUT credit,
    //     so the NEXT ordinary progression step at `objectiveScore = 5` with UI change mints ZERO delayed `score:5` milestones
    //     (whereas a subsequent ordinary step genuinely raising `5 -> 6` DOES mint `score:6`!)
    // =========================================================================
    let maintScoreTracker = createInitialHeartbeatTrackerState(0)
    // Maintenance step raises score 0 -> 5 (`updateBaselineWithoutCredit: true`)
    const maintStepOut = detectCertifiedMacroMilestone({
      tracker: maintScoreTracker,
      stepIndex: 2,
      objectiveScoreAfter: 5,
      updateBaselineWithoutCredit: true,
    })
    expect(maintStepOut.certifiedMilestoneKey).toBeUndefined()
    expect(maintStepOut.tracker.maxVerifiedObjectiveScore).toBe(5)
    maintScoreTracker = maintStepOut.tracker

    // Next ordinary step stays at score 5 with UI change -> MUST NOT mint delayed `score:5`!
    const nextOrdinaryAt5 = detectCertifiedMacroMilestone({
      tracker: maintScoreTracker,
      stepIndex: 3,
      objectiveScoreAfter: 5,
    })
    expect(nextOrdinaryAt5.certifiedMilestoneKey).toBeUndefined()

    // Positive control: subsequent ordinary step genuinely raising score 5 -> 6 DOES mint `score:6`!
    const nextOrdinaryAt6 = detectCertifiedMacroMilestone({
      tracker: nextOrdinaryAt5.tracker,
      stepIndex: 4,
      objectiveScoreAfter: 6,
    })
    expect(nextOrdinaryAt6.certifiedMilestoneKey).toBe('score:6')

    // (b) FULL PRODUCTION CALL CHAIN (`recordStepAndMaybeScheduleReflection -> appendStepEvidenceToRingBuffer -> detectCertifiedMacroMilestone`)
    //     (`M13-1-R7 P1-10 D`):
    //     - Initial score `0`;
    //     - Step 1 (`isMaintenanceStep: true`, `uiChanged: true`, score `0 -> 5`): `certifiedMilestoneKey === undefined`,
    //       `expectationStatus === 'satisfied'`, AND `heartbeat.maxVerifiedObjectiveScore === 5`!
    //     - Step 2 (`isMaintenanceStep: true`, `uiChanged: false` [real failure], score `5 -> 9`): `maxVerifiedObjectiveScore` stays `5`!
    //     - Step 3 (`isMaintenanceStep: false`, `uiChanged: true`, score `5 -> 5`): `certifiedMilestoneKey === undefined` (ZERO delayed `score:5`!)
    //     - Step 4 (`isMaintenanceStep: false`, `uiChanged: true`, score `5 -> 6`): `certifiedMilestoneKey === 'score:6'`!
    const fullChainRefl = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
      initialScore: 0,
    })
    const fullChainReg = createAgentModelAdapterRegistry()
    const makeScoreObs = (id: string, text: string): AtomicSurfaceObservation => makeDummyObs({
      observationId: id,
      surfaceHash: `rev-${id}`,
      url: `https://mock.local/score/${id}`,
      visibleTextBlocks: [{ region: 'main', text }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Act', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
    })
    const s0Obs = makeScoreObs('s0', 'Baseline 0')
    const s1Obs = makeScoreObs('s1', 'Maintenance Restored Supplies (+5)')
    const s2Obs = makeScoreObs('s2', ' ordinary action at score 5')
    const s3Obs = makeScoreObs('s3', 'Real progression score 6')

    const mrsMaintStep1 = await recordStepAndMaybeScheduleReflection({
      state: fullChainRefl,
      sessionId: 'r10-full-chain',
      gameId: 'r10_maint_score_chain',
      goal: 'Progress',
      goalMode: 'directed',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 1,
      beforeObservation: s0Obs,
      afterObservation: s1Obs,
      beforeSceneKey: 'camp',
      afterSceneKey: 'camp_healed',
      beforeScore: 0,
      afterScore: 5,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Act' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: false,
      isMaintenanceStep: true,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: fullChainReg,
    })
    expect(mrsMaintStep1.certifiedMilestoneKey).toBeUndefined()
    expect(fullChainRefl.ringBuffer.at(-1)?.outcome.expectationStatus).toBe('satisfied')
    expect(fullChainRefl.heartbeat.maxVerifiedObjectiveScore).toBe(5)

    // Failed maintenance step (`uiChanged: false`) MUST NOT advance baseline!
    await recordStepAndMaybeScheduleReflection({
      state: fullChainRefl,
      sessionId: 'r10-full-chain',
      gameId: 'r10_maint_score_chain',
      goal: 'Progress',
      goalMode: 'directed',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 2,
      beforeObservation: s1Obs,
      afterObservation: s1Obs,
      beforeSceneKey: 'camp_healed',
      afterSceneKey: 'camp_healed',
      beforeScore: 5,
      afterScore: 9,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Act' },
      dispatched: true,
      uiChanged: false,
      canonicalProgress: false,
      isMaintenanceStep: true,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: fullChainReg,
    })
    expect(fullChainRefl.heartbeat.maxVerifiedObjectiveScore).toBe(5)

    // Next ordinary step at score 5 -> ZERO delayed `score:5` milestone!
    const mrsOrdinaryAt5 = await recordStepAndMaybeScheduleReflection({
      state: fullChainRefl,
      sessionId: 'r10-full-chain',
      gameId: 'r10_maint_score_chain',
      goal: 'Progress',
      goalMode: 'directed',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 3,
      beforeObservation: s1Obs,
      afterObservation: s2Obs,
      beforeSceneKey: 'camp_healed',
      afterSceneKey: 'trail_1',
      beforeScore: 5,
      afterScore: 5,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Act' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      isMaintenanceStep: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: fullChainReg,
    })
    expect(mrsOrdinaryAt5.certifiedMilestoneKey).toBeUndefined()
    expect(fullChainRefl.heartbeat.certifiedMilestoneKeys).not.toContain('score:5')

    // Next ordinary step raising score `5 -> 6` -> mints `'score:6'`!
    const mrsOrdinaryAt6 = await recordStepAndMaybeScheduleReflection({
      state: fullChainRefl,
      sessionId: 'r10-full-chain',
      gameId: 'r10_maint_score_chain',
      goal: 'Progress',
      goalMode: 'directed',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 4,
      beforeObservation: s2Obs,
      afterObservation: s3Obs,
      beforeSceneKey: 'trail_1',
      afterSceneKey: 'trail_2',
      beforeScore: 5,
      afterScore: 6,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Act' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      isMaintenanceStep: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: fullChainReg,
    })
    expect(mrsOrdinaryAt6.certifiedMilestoneKey).toBe('score:6')

    // (c) Same-step post-checkpoint hypothesis revocation (`M13-1-R7 P1-10 C` `savedMutationSeq`):
    //     Step 1 Turn 1 (`cStep = 1`) saves `cp-same-step`; Step 1 Turn 2 (still `cStep = 1`!) stages `hyp-same-step`;
    //     Step 1 Turn 3 restores `cp-same-step`; Step 1 Turn 4 completes `goal-ss` -> `hyp-same-step` WAS REVOKED (`0` proofs)!
    let ssTurn = 0
    let ssOpened = false
    const makeSsObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `ss-${ssTurn}-${ssOpened ? 'open' : 'shut'}`,
      surfaceHash: `rev-ss-${ssOpened ? 'open' : 'shut'}`,
      url: 'https://mock.local/ss',
      visibleTextBlocks: [{ region: 'main', text: ssOpened ? 'SS_GATE_OPENED' : 'SS_GATE_SHUT' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Open', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
      diffFromPrevious: makeUiDiff(ssOpened),
    })
    const sameStepRestoreRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r10-same-step-restore',
        gameId: 'r10_same_step_hypothesis_revoked',
        displayName: 'R10 Same-Step Hypothesis Revoked On Restore',
        entryUrl: 'https://mock.local/ss',
        goal: 'Open gate.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'goal-ss',
          title: 'Open SS Gate',
          advanceWhen: { kind: 'text_matches', pattern: 'SS_GATE_OPENED' },
          maxStepsBudget: 5,
        }],
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
          checkpoint: { slots: 'unbounded' },
        },
        observe: async () => makeSsObs(),
        checkpoint: async () => ({ slotId: 'cp-same-step' }),
        restore: async () => {
          ssOpened = false
          return { observation: makeSsObs() }
        },
        executeAction: async () => {
          ssOpened = true
          return { dispatched: true, actionSummary: 'click Open', afterObservation: makeSsObs(), evidenceRefs: ['ev-ss'] }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{
          hypothesisId: 'hyp-same-step-after-save',
          blockedGoalId: 'goal-ss',
          targetPredicate: { kind: 'text_matches', pattern: 'SS_GATE_OPENED' },
        }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          ssTurn += 1
          if (ssTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'ss-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { slotId: 'cp-same-step', label: 'Same step CP' }, rationale: 'Save.' }),
              latencyMs: 1,
            }
          }
          if (ssTurn === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'ss-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: {}, rationale: 'Stage on same step after save.' }),
              latencyMs: 1,
            }
          }
          if (ssTurn === 3) {
            return {
              requestId: inv.requestId,
              adapterId: 'ss-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-same-step', reason: 'undo_same_step_hyp' }, rationale: 'Restore.' }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'ss-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Open gate on restored branch.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: createAutonomousCampaignRunPolicy({
        checkpoint: 'exploration',
        epistemic: {
          mode: 'proactive',
          capabilities: ['epistemic.search'],
          persistVerifiedKnowledge: true,
        },
      }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
    })
    expect(sameStepRestoreRes.restoresUsed).toBe(1)
    expect(sameStepRestoreRes.resolvedObjectiveIds).toContain('goal-ss')
    // Same-step post-checkpoint hypothesis WAS REVOKED on restore, so ZERO proofs were minted!
    expect(Object.keys(sameStepRestoreRes.verificationProofs ?? {})).toEqual([])
  })

  it('m13-1-r8 r01: blocks cross-scene same-name entity strongProof, Kleene any(unknown, false->true), all(stale_eq, fresh), partial resource probe age refresh, and missing-instance R3 exits', async () => {
    // (a) `P0-01 ①`: Scene A `door.open=false` (before, step 10) -> Scene B `door.open=true` (after, step 10) MUST NOT grant `strongProof`!
    const sceneATable = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'door',
      kind: 'door',
      sceneKey: 'scene_A',
      sceneScoped: true,
      observedPhase: 'before',
      attributeOrigin: 'world_observed',
      attrs: { open: false, count: 1 },
      stepIndex: 10,
    })
    const sceneBTable = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'door',
      kind: 'door',
      sceneKey: 'scene_B',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { open: true, count: 5 },
      stepIndex: 10,
    })
    const crossSceneEq = evaluateSemanticPredicate(
      { kind: 'entity_attr_equals', entityKey: 'door', attr: 'open', expected: true },
      { observation: makeDummyObs(), currentSceneKey: 'scene_B', entityTable: sceneBTable, currentStepIndex: 10, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'scene_A', entityTable: sceneATable, currentStepIndex: 10, requireWorldObservedEntities: true },
    )
    expect(crossSceneEq.proof?.strongProof).toBe(false)
    const crossSceneInc = evaluateSemanticPredicate(
      { kind: 'entity_attr_increased', entityKey: 'door', attr: 'count', baselineValue: 1, minDelta: 1 },
      { observation: makeDummyObs(), currentSceneKey: 'scene_B', entityTable: sceneBTable, currentStepIndex: 10, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'scene_A', entityTable: sceneATable, currentStepIndex: 10, requireWorldObservedEntities: true },
    )
    expect(crossSceneInc.satisfied).toBe(false)

    // Missing `observedPhase` on `before` MUST NOT satisfy strict `'before'` phase check!
    const missingPhaseBefore = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'door',
      kind: 'door',
      sceneKey: 'scene_A',
      sceneScoped: true,
      attributeOrigin: 'world_observed',
      attrs: { open: false },
      stepIndex: 10,
    })
    const sameSceneAfter = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'door',
      kind: 'door',
      sceneKey: 'scene_A',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { open: true },
      stepIndex: 10,
    })
    const missingPhaseRes = evaluateSemanticPredicate(
      { kind: 'entity_attr_equals', entityKey: 'door', attr: 'open', expected: true },
      { observation: makeDummyObs(), currentSceneKey: 'scene_A', entityTable: sameSceneAfter, currentStepIndex: 10, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'scene_A', entityTable: missingPhaseBefore, currentStepIndex: 10, requireWorldObservedEntities: true },
    )
    expect(missingPhaseRes.proof?.strongProof).toBe(false)

    // (b) `P0-01 ②`: Kleene 3-valued `any(unknown_leaf, false->true_leaf)` => overall before is `unknown` -> `strongProof: false`!
    const beforeKnownBOnly = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'lever_b',
      kind: 'door',
      sceneKey: 'hall',
      sceneScoped: true,
      observedPhase: 'before',
      attributeOrigin: 'world_observed',
      attrs: { pulled: false },
      stepIndex: 5,
    })
    const afterKnownBOnly = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'lever_b',
      kind: 'door',
      sceneKey: 'hall',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { pulled: true },
      stepIndex: 5,
    })
    const kleeneAny = evaluateSemanticPredicate(
      {
        kind: 'any',
        predicates: [
          { kind: 'entity_attr_equals', entityKey: 'lever_a_unknown', attr: 'pulled', expected: true },
          { kind: 'entity_attr_equals', entityKey: 'lever_b', attr: 'pulled', expected: true },
        ],
      },
      { observation: makeDummyObs(), currentSceneKey: 'hall', entityTable: afterKnownBOnly, currentStepIndex: 5, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'hall', entityTable: beforeKnownBOnly, currentStepIndex: 5, requireWorldObservedEntities: true },
    )
    expect(kleeneAny.satisfied).toBe(true)
    expect(kleeneAny.proof?.newlySatisfied).toBe(false)
    expect(kleeneAny.proof?.strongProof).toBe(false)

    // `all(stale_cached_eq, fresh_strong_leaf)` MUST NOT emit `strongProof: true` because stale child has `afterObservationValid: false`!
    let staleAllBefore = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'cached_seal',
      kind: 'door',
      sceneKey: 'hall',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { active: true },
      stepIndex: 2, // STALE (step 2 != step 5)!
    })
    staleAllBefore = upsertEntityRecord(staleAllBefore, {
      entityKey: 'lever_b',
      kind: 'door',
      sceneKey: 'hall',
      sceneScoped: true,
      observedPhase: 'before',
      attributeOrigin: 'world_observed',
      attrs: { pulled: false },
      stepIndex: 5,
    })
    const staleAllAfter = upsertEntityRecord(staleAllBefore, {
      entityKey: 'lever_b',
      kind: 'door',
      sceneKey: 'hall',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { pulled: true },
      stepIndex: 5,
    })
    const staleAllRes = evaluateSemanticPredicate(
      {
        kind: 'all',
        predicates: [
          { kind: 'entity_attr_equals', entityKey: 'cached_seal', attr: 'active', expected: true },
          { kind: 'entity_attr_equals', entityKey: 'lever_b', attr: 'pulled', expected: true },
        ],
      },
      { observation: makeDummyObs(), currentSceneKey: 'hall', entityTable: staleAllAfter, currentStepIndex: 5, requireWorldObservedEntities: true },
      { observation: makeDummyObs(), currentSceneKey: 'hall', entityTable: staleAllBefore, currentStepIndex: 5, requireWorldObservedEntities: true },
    )
    expect(staleAllRes.satisfied).toBe(true)
    expect(staleAllRes.proof?.afterObservationValid).toBe(false)
    expect(staleAllRes.proof?.strongProof).toBe(false)

    // (c) `P0-01 ③`: Partial resource probe (`resource:fuel.capacity` ONLY) MUST NOT refresh cached `currentValue`/`recovered` age!
    let fuelTurn = 0
    const makeFuelObs = (semantic: Record<string, number>): AtomicSurfaceObservation => makeDummyObs({
      observationId: `fuel-${++fuelTurn}`,
      surfaceHash: `rev-fuel-${fuelTurn}`,
      url: 'https://mock.local/fuel',
      layerV2: { semantic },
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Check Gauge', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 32 } }],
      diffFromPrevious: makeUiDiff(true),
    })
    const fuelCoord = createCampaignCoordinatorState({
      campaignId: 'r8-fuel-probe',
      rootIntent: 'Test per-attribute resource freshness',
      maxCampaignActions: 10,
    })
    fuelCoord.resources = [{
      channelId: 'fuel',
      ownerKey: 'party',
      role: 'survival',
      unitKey: 'liters',
      estimate: { lower: 80, upper: 80, capacity: 100, confidence: 1 },
      refreshScope: 'campaign',
      depletionEffect: 'terminal_risk',
      evidenceRefs: ['ev-fuel-0'],
      lastObservedAt: 0,
    }]
    let curFuelObs = makeFuelObs({ 'resource:fuel.current': 80, 'resource:fuel.capacity': 100 })
    const fuelRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r8-fuel-prof',
        gameId: 'r8_partial_resource_probe',
        displayName: 'R8 Partial Resource Probe',
        entryUrl: 'https://mock.local/fuel',
        goal: 'Inspect gauge.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curFuelObs,
        executeAction: async () => {
          // Step 1 after emits ONLY `resource:fuel.capacity` — NEVER `current`!
          curFuelObs = makeFuelObs({ 'resource:fuel.capacity': 100 })
          return { dispatched: true, actionSummary: 'click Check Gauge', afterObservation: curFuelObs, evidenceRefs: ['ev-fuel-1'] }
        },
      },
      initialCampaignState: fuelCoord,
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'fuel-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Check.' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const fuelMeta = fuelRes.entityTableSnapshot?.entities.resource_channel_fuel?.worldObservedMeta
    expect(fuelMeta?.capacity?.observedPhase).toBe('after')
    expect(fuelMeta?.currentvalue?.observedPhase).toBe('before')
    // Derived `recovered` / `ratio` MUST NOT be promoted to `'after'` when only `capacity` was freshly probed!
    expect(fuelMeta?.recovered?.observedPhase).toBeUndefined()
    expect(fuelMeta?.ratio?.observedPhase).toBeUndefined()

    // (d) `P0-01 ④`: Missing `objectiveInstanceId` on `initialObjectiveTree` is auto-hydrated before Stage 2,
    //     AND reflection supervisor strictly caps unbound/wrong-step tracker evaluations at `R2` (never `R3`)!
    const unhydratedTree = {
      rootGoal: 'Hydrate me',
      revision: 1,
      subgoals: [{
        objectiveId: 'sub-no-inst',
        title: 'No Initial Instance ID',
        advanceWhen: { kind: 'text_matches' as const, pattern: 'NEVER_MATCH' },
        maxStepsBudget: 6,
        status: 'active' as const,
        stepsSpent: 0,
      }],
    }
    const hydratedRun = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r8-hydr',
        gameId: 'r8_hydrate_instance',
        displayName: 'R8 Hydrate Instance',
        entryUrl: 'https://mock.local/hydr',
        goal: 'Hydrate.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeDummyObs({ elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Go', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }] }),
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: makeDummyObs(), evidenceRefs: [] }),
      },
      initialObjectiveTree: unhydratedTree,
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'h-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'go' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(hydratedRun.objectiveTreeSnapshot?.subgoals[0]?.objectiveInstanceId).toMatch(/^objinst:/)

    // Reflection supervisor R3 gate with empty `activeObjectiveInstanceIdAtApply` -> capped at R2 even with certified milestone + alternative branch!
    const r3RefState = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
      policy: { recoveryTtlSteps: 2 },
      initialScore: 0,
    })
    const r3OriginObs = makeDummyObs({ observationId: 'r3-o1', surfaceHash: 'h-r3-1', url: 'https://mock.local/r3/room1' })
    const r3BranchObs = makeDummyObs({ observationId: 'r3-o2', surfaceHash: 'h-r3-2', url: 'https://mock.local/r3/room2' })
    const r3AfterObs = makeDummyObs({ observationId: 'r3-o3', surfaceHash: 'h-r3-3', url: 'https://mock.local/r3/room3' })
    const r3OriginSketch = buildSemanticObservationSketch({
      observation: r3OriginObs,
      stepIndex: 1,
      timelineEpoch: 0,
      sceneKey: 'room_1',
    })
    r3RefState.pendingEvaluations.push({
      eventId: 'mrs-missing-inst-1',
      timelineEpoch: 0,
      triggerStep: 1,
      appliedStep: 2,
      evaluateAtStep: 3,
      triggerReason: 'pressure_fast',
      verdict: {
        classification: 'navigation_oscillation',
        diagnosisSummary: 'Try side gate',
        retractMemoryKeys: [],
        evidenceStepIndices: [1],
        confidence: 0.9,
      },
      retractedMemoryKeys: [],
      originHubId: r3OriginSketch.decisionHubId,
      originHubSketch: r3OriginSketch,
      activeObjectiveIdAtApply: 'goal-1',
      activeObjectiveInstanceIdAtApply: undefined,
      scoreAtApply: 0,
      pressureAtTrigger: { fast: 0.85, slow: 0.5 },
      filmstripSteps: [1, 2],
      redirectCount: 0,
      dismissExemptCount: 0,
      sawProbeSucceeded: false,
      pendingAlternativeExit: false,
      resolvedOriginFocusTrapViaCursorShift: false,
      sawAlternativeBranch: false,
      sawCausalBreakthroughOnAlternativeBranch: false,
      sawCertifiedMilestone: false,
      returnedToOriginHubAfterExit: false,
      relapsedCooledActionInSecondHalf: false,
    })
    const r3Reg = createAgentModelAdapterRegistry()
    await recordStepAndMaybeScheduleReflection({
      state: r3RefState,
      sessionId: 'r3-cap-sess',
      gameId: 'r3-cap-game',
      goal: 'G',
      goalMode: 'autonomous',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 2,
      beforeObservation: r3OriginObs,
      afterObservation: r3BranchObs,
      beforeSceneKey: 'room_1',
      afterSceneKey: 'room_2',
      beforeScore: 0,
      afterScore: 0,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Side Corridor' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: r3Reg,
    })
    const r3CapOut = await recordStepAndMaybeScheduleReflection({
      state: r3RefState,
      sessionId: 'r3-cap-sess',
      gameId: 'r3-cap-game',
      goal: 'G',
      goalMode: 'autonomous',
      runPolicy: DEFAULT_RUN_POLICY,
      hasSavedCheckpoints: false,
      stepIndex: 3,
      beforeObservation: r3BranchObs,
      afterObservation: r3AfterObs,
      beforeSceneKey: 'room_2',
      afterSceneKey: 'room_3',
      beforeScore: 0,
      afterScore: 10,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click Door' },
      dispatched: true,
      uiChanged: true,
      canonicalProgress: true,
      completedSubgoalsThisStep: [{
        objectiveId: 'goal-1',
        objectiveInstanceId: 'objinst:goal-1:s1',
        title: 'Goal 1',
        advanceWhen: { kind: 'entity_attr_equals', entityKey: 'gate', attr: 'open', expected: true },
        maxStepsBudget: 5,
        status: 'completed',
        stepsSpent: 1,
        completedAtStep: 3,
        completionProof: { kind: 'entity_attr_equals', satisfied: true, newlySatisfied: true, strongProof: true, matchedChildren: [] },
      }],
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: r3Reg,
    })
    expect(r3CapOut.certifiedMilestoneKey).toBeDefined()
    expect(r3RefState.emittedRecoveryEvents).toHaveLength(1)
    expect(r3RefState.emittedRecoveryEvents[0]?.outcomeGrade).toBe('R2')
  })

  it('m13-1-r8 r03 & r04 & r05: activates exact winningCandidate on duplicate goalIds, skips failed hydration to 2nd candidate, mints fresh kernel preemption IDs, and blocks empty-ledger exhausted bookmark resume inside runAtomicGameAgentSession', async () => {
    // (a) `P1-02`: Duplicate `goalId` across different layers activates exact `winningCandidate` (higher-priority layer wins, NOT `.find(goalId)`)!
    const dupState = createCampaignCoordinatorState({
      campaignId: 'r8-dup-goal-id',
      rootIntent: 'Duplicate goalId arbitration',
      maxCampaignActions: 20,
    })
    const dupArb = arbitrateCampaignObjectives({
      state: dupState,
      candidates: [
        {
          layer: 'standard_p0_p1_p2',
          goalId: 'shared-goal-x',
          title: 'Low Priority Standard',
          reason: 'low_std',
          objectiveSpec: { objectiveId: 'shared-goal-x', title: 'Low Priority Standard', advanceWhen: { kind: 'text_matches', pattern: 'LOW' }, maxStepsBudget: 4 },
        },
        {
          layer: 'emergency_survival',
          goalId: 'shared-goal-x',
          title: 'High Priority Emergency',
          reason: 'high_emerg',
          objectiveSpec: { objectiveId: 'shared-goal-x', title: 'High Priority Emergency', advanceWhen: { kind: 'text_matches', pattern: 'HIGH' }, maxStepsBudget: 12 },
        },
      ],
      currentFrontierFingerprint: 'room_1',
      stepIndex: 1,
    })
    expect(dupArb.winningCandidate?.layer).toBe('emergency_survival')
    expect(dupArb.winningCandidate?.title).toBe('High Priority Emergency')
    expect(dupArb.activatedPreemptionInstanceId).toMatch(/^kpinst:shared-goal-x:/)

    // (b) `P1-05`: Inside live `runAtomicGameAgentSession`, a suspended bookmark whose `savedLease` is already exhausted
    //     (`budget=8, spent=3, leaseHorizonSteps=3, stepsSinceLastRenewal=3`) with EMPTY `leaseLedgerByScopeKey: {}`
    //     MUST BE REJECTED fail-closed, AND Stage 2 MUST skip forward cleanly to the next eligible pending subgoal (`P1-02`)!
    const bmObs = makeDummyObs({
      observationId: 'r8-r05-obs',
      surfaceHash: 'rev-r8-r05',
      url: 'https://mock.local/r8-r05',
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Step', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 30 } }],
    })
    const bmScopeKey = computeDomSceneScopeKey(bmObs)
    const emptyLedgerCoord = createCampaignCoordinatorState({
      campaignId: 'r8-empty-ledger-bm',
      rootIntent: 'Reject exhausted bookmark with empty ledger',
      maxCampaignActions: 20,
    })
    const exhaustedBmSpec = {
      objectiveId: 'bm-exhausted-empty-ledger',
      objectiveInstanceId: 'objinst:bm-exhausted:1',
      title: 'Exhausted Bookmark',
      advanceWhen: { kind: 'text_matches' as const, pattern: 'NEVER' },
      maxStepsBudget: 8,
      status: 'suspended' as const,
      stepsSpent: 3,
      leaseHorizonSteps: 3,
      stepsSinceLastRenewal: 3,
    }
    emptyLedgerCoord.bookmarks.push({
      bookmarkId: 'bm-r8-1',
      campaignId: 'r8-empty-ledger-bm',
      parentGoalId: 'campaign-root:r8-empty-ledger-bm',
      suspendedObjectiveId: 'bm-exhausted-empty-ledger',
      preemptingObjectiveId: 'preempt-done',
      preemptingInstanceId: 'kpinst:preempt-done:e0:s1:1',
      frontierFingerprint: bmScopeKey,
      requireReturnToFrontier: false,
      resumePredicates: [],
      linkedLeadIds: [],
      remainingActiveBudget: 5,
      savedLease: {
        objectiveId: 'bm-exhausted-empty-ledger',
        targetFingerprint: 'exhausted bookmark',
        leaseScopeKey: resolveCanonicalObjectiveSpecScopeKey({ spec: exhaustedBmSpec }),
        leaseHorizonSteps: 3,
        leaseExtensionSteps: 6,
        stepsSinceLastRenewal: 3,
        verifiedWaypointKeys: [],
        lastRenewedAtStep: 1,
        stalled: false,
      },
      progressEvidenceRefs: [],
      suspendedAtStep: 1,
      reason: 'preempted_for_test',
      timelineEpoch: 0,
    })
    emptyLedgerCoord.verifiedPreemptorInstanceIds = ['kpinst:preempt-done:e0:s1:1']
    emptyLedgerCoord.goals['preempt-done'] = {
      goalId: 'preempt-done',
      preemptionInstanceId: 'kpinst:preempt-done:e0:s1:1',
      parentId: 'root',
      level: 'tactical',
      title: 'Preempt Done',
      status: 'verified',
      linkedLeadIds: [],
      frontierFingerprint: bmScopeKey,
      resumePredicates: [],
      prerequisiteGoalIds: [],
      successSignals: [],
      falsificationSignals: [],
      evidenceRefs: [],
      activeStepsSpent: 1,
      maxActiveStepsBudget: 4,
      lastVerifiedProgressStep: 1,
    }
    expect(Object.keys(emptyLedgerCoord.leaseLedgerByScopeKey)).toEqual([])
    const r05LiveRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r8-r05-p',
        gameId: 'r8_r05_empty_ledger_bm',
        displayName: 'R8 R05 Empty Ledger BM',
        entryUrl: 'https://mock.local/r8-r05',
        goal: 'Fallback to valid pending.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => bmObs,
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Step', afterObservation: bmObs, evidenceRefs: [] }),
      },
      initialCampaignState: emptyLedgerCoord,
      initialObjectiveTree: {
        rootGoal: 'Fallback to valid pending',
        revision: 1,
        subgoals: [
          exhaustedBmSpec,
          {
            objectiveId: 'valid-fallback-pending',
            title: 'Valid Fallback Pending',
            advanceWhen: { kind: 'text_matches', pattern: 'DONE' },
            maxStepsBudget: 8,
            status: 'pending',
            stepsSpent: 0,
          },
        ],
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'r8-r05-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'step' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(r05LiveRes.trace[0]?.activeObjectiveId).not.toBe('bm-exhausted-empty-ledger')
    expect(r05LiveRes.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveId === 'bm-exhausted-empty-ledger')?.status).toBe('suspended')
  })

  it('m13-1-r8 r06 & r07: unifies Pixel press_key bindings without manual injection, blocks stale subject-effect inheritance, preserves Devanagari combining marks, and rejects unenumerated dialogue baselines', async () => {
    // (a) `P1-06`: Kernel `recordStateGraphActionBinding` stores `'press_key right'`, and Pixel P2 `'right'` matches it WITHOUT manual `actionBindings` injection!
    let pixMem = createGenericVisualPlaceMemory()
    pixMem = recordVisualPlace(pixMem, { meanLuminance: 105, isDarkFrame: false, perceptualHash: '1122334455667788' }, 1).memory
    const pid = pixMem.anchors[0]!.placeId
    let g = createUnifiedStateGraph()
    g = recordStateGraphScene(g, { sceneKey: pid, label: 'Pixel Room', candidateActions: ['press_key right', 'press_key up'], stepIndex: 1 })
    g = recordStateGraphActionBinding(g, {
      sceneKey: pid,
      actionSig: 'press_key right',
      subjectEntityId: 'stone_switch',
      effectFingerprint: 'eff:world_delta:stone_switch.pressed=true',
      stepIndex: 1,
    })
    expect(resolveStateGraphActionBinding(g, pid, 'right')?.subjectEntityId).toBe('stone_switch')
    const tomb = createMilestoneTombstone({
      milestoneId: 'ms-stone-switch',
      timelineEpoch: 0,
      subjectFingerprint: 'entity_subj:stone_switch',
      effectFingerprint: 'eff:world_delta:stone_switch.pressed=true',
      subjectSceneKey: pid,
      subjectEntityId: 'stone_switch',
      verifiedAtStep: 1,
    })
    const pixSynth = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: { rootGoal: 'Explore', revision: 1, subgoals: [] },
      leadLedger: { revision: 1, leads: {} },
      stateGraph: g,
      placeMemory: pixMem,
      observation: makeDummyObs({ surfaceMode: 'pixel', availableKeys: ['right', 'up'] }),
      isPixelObs: true,
      currentSceneKey: pid,
      promptMode: 'v3.2',
      stepIndex: 2,
      tombstones: [tomb],
    })
    expect(pixSynth.synthesisTier).toBe('P2_topology_frontier')
    expect(pixSynth.objectiveTree.subgoals[0]?.title).not.toContain('right')
    expect(pixSynth.objectiveTree.subgoals[0]?.title).toContain('up')

    // Subject change on same action MUST NOT inherit previous subject's `effectFingerprint`!
    let g2 = recordStateGraphActionBinding(createUnifiedStateGraph(), {
      sceneKey: 'control_room',
      actionSig: 'click Use Panel',
      subjectEntityId: 'panel_a',
      effectFingerprint: 'eff:unlock_a',
      stepIndex: 1,
    })
    g2 = recordStateGraphActionBinding(g2, {
      sceneKey: 'control_room',
      actionSig: 'click Use Panel',
      subjectEntityId: 'panel_b',
      stepIndex: 2,
    })
    const panelBinding = resolveStateGraphActionBinding(g2, 'control_room', 'click Use Panel')
    expect(panelBinding?.subjectEntityId).toBe('panel_b')
    expect(panelBinding?.effectFingerprint).toBeUndefined()

    // (b) `P1-07`: Devanagari combining marks (`'क'` vs `'का'`) & >48-char long prefixes stay distinct across EntityTable & Tombstone!
    expect(normalizeCanonicalUnicodeEntitySlug('क')).not.toBe(normalizeCanonicalUnicodeEntitySlug('का'))
    expect(normalizeEntityKey('gate_क')).not.toBe(normalizeEntityKey('gate_का'))
    expect(normalizeSemanticSubjectSlug('gate_क')).not.toBe(normalizeSemanticSubjectSlug('gate_का'))
    const longPrefix = 'ancient_obsidian_vault_corridor_chamber_northern_wing_pedestal_number_'
    expect(normalizeCanonicalUnicodeEntitySlug(`${longPrefix}alpha_1`)).not.toBe(
      normalizeCanonicalUnicodeEntitySlug(`${longPrefix}beta_2`),
    )
    expect(normalizeCanonicalUnicodeEntitySlug(`${longPrefix}alpha_1`.repeat(2))).not.toBe(
      normalizeCanonicalUnicodeEntitySlug(`${longPrefix}beta_2`.repeat(2)),
    )

    // Out-of-dialogue `menuitem` with custom `containerId: 'hud_bag'` MUST be excluded from dialogue option buckets!
    const hudBagEnum = extractObservedDialogueEnumeration(makeDummyObs({
      hasActiveDialog: true,
      layerV2: { semantic: { 'dialogue:speakerEntityId': 'npc_merchant' } },
      elements: [
        { ref: 'e1', source: 'dom', role: 'menuitem', tag: 'button', name: 'Use Potion', inDialog: false, containerId: 'hud_bag', disabled: false, bbox: { x: 600, y: 20, width: 100, height: 30 } },
      ],
    }))
    expect(hudBagEnum.optionsBySubject.hud_bag).toBeUndefined()
    expect(hudBagEnum.optionsBySubject.npc_merchant).toBeUndefined()
    // Unenumerated open dialogue (no `dialogueOptionsEnumerated` & no `inDialog`/`choices` elements) MUST NOT mark speaker enumerated!
    expect(hudBagEnum.enumeratedSubjects.has('npc_merchant')).toBe(false)
  })

  it('m13-1-r8 r08: blocks post-TTL consecutive impasse retries, step t+1 evidence borrowing, forged request fields, continuation fork collisions, canonical JSON key reordering, and count inflation', async () => {
    // (a) `P0-03 ③`: Recursive `canonicalJsonStringify` makes nested key order invariant for digests & proof verification!
    const ruleDigestA = computeCanonicalRuleSemanticDigest('Canon Rule', 'Check nested predicate order')
    const ruleDigestB = computeCanonicalRuleSemanticDigest('Canon Rule', 'Check nested predicate order')
    expect(ruleDigestA).toBe(ruleDigestB)
    const skillDigestA = computeCanonicalSkillSemanticDigest({
      name: 'Canon Skill',
      description: 'Open door',
      precondition: { kind: 'all', predicates: [{ kind: 'entity_attr_equals', entityKey: 'door', attr: 'open', expected: true }] },
      termination: { kind: 'text_matches', pattern: 'OK' },
      steps: [{ op: 'click', targetName: 'Open' }],
      interruptOn: ['dialog_opened', 'scene_changed'],
      maxMicroSteps: 4,
    })
    const skillDigestB = computeCanonicalSkillSemanticDigest({
      maxMicroSteps: 4,
      interruptOn: ['dialog_opened', 'scene_changed'],
      steps: [{ targetName: 'Open', op: 'click' }],
      termination: { pattern: 'OK', kind: 'text_matches' },
      precondition: { predicates: [{ expected: true, attr: 'open', entityKey: 'door', kind: 'entity_attr_equals' }], kind: 'all' },
      description: 'Open door',
      name: 'Canon Skill',
    })
    expect(skillDigestA).toBe(skillDigestB)

    // Proof verification requires non-empty `blockedGoalInstanceId` (`P0-02 ④` & `P1-NEW-02`) AND canonical digest is key-order invariant!
    const validProof: KnowledgeVerificationProof = {
      proofId: 'proof-r8-1',
      domainId: 'r8_domain',
      hypothesisId: 'hyp-r8-1',
      requestId: 'req-r8-1',
      incidentId: 'inc-r8-1',
      blockedGoalId: 'goal-r8-1',
      blockedGoalInstanceId: 'objinst:goal-r8-1:s1',
      timelineId: 'tl-r8-1',
      timelineEpoch: 0,
      verifiedAtStep: 3,
      dispatchReceiptRefs: ['tx-1'],
      beforeEvidenceRefs: ['obs-before'],
      afterEvidenceRefs: ['obs-after'],
      matchedSignals: [{
        kind: 'predicate_became_true',
        predicate: { kind: 'entity_attr_equals', entityKey: 'door', attr: 'open', expected: true },
      }],
      blockedObstacleResolved: true,
      verifiedMilestoneId: 'ms-r8-1',
      attributionAccepted: true,
    }
    const reorderedProof: KnowledgeVerificationProof = {
      attributionAccepted: true,
      verifiedMilestoneId: 'ms-r8-1',
      blockedObstacleResolved: true,
      matchedSignals: [{
        predicate: { expected: true, attr: 'open', entityKey: 'door', kind: 'entity_attr_equals' },
        kind: 'predicate_became_true',
      }],
      afterEvidenceRefs: ['obs-after'],
      beforeEvidenceRefs: ['obs-before'],
      dispatchReceiptRefs: ['tx-1'],
      verifiedAtStep: 3,
      timelineEpoch: 0,
      timelineId: 'tl-r8-1',
      blockedGoalInstanceId: 'objinst:goal-r8-1:s1',
      blockedGoalId: 'goal-r8-1',
      incidentId: 'inc-r8-1',
      requestId: 'req-r8-1',
      hypothesisId: 'hyp-r8-1',
      domainId: 'r8_domain',
      proofId: 'proof-r8-1',
    }
    expect(computeKnowledgeVerificationProofCanonicalDigest(validProof)).toBe(
      computeKnowledgeVerificationProofCanonicalDigest(reorderedProof),
    )
    expect(isValidKnowledgeVerificationProof(validProof)).toBe(true)
    const missingInstProof: KnowledgeVerificationProof = {
      ...validProof,
      blockedGoalInstanceId: '',
    }
    expect(isValidKnowledgeVerificationProof(missingInstProof, {
      kernelRequestRegistry: new Map([['req-r8-1', {
        requestId: 'req-r8-1',
        incidentId: 'inc-r8-1',
        blockedGoalId: 'goal-r8-1',
        blockedGoalInstanceId: 'objinst:goal-r8-1:s1',
        timelineId: 'tl-r8-1',
        timelineEpoch: 0,
        authorizedCapability: 'epistemic.search',
        requestedAtStep: 2,
      }]]),
    })).toBe(false)

    // (b) `P0-02 ⑤` & `P1-NEW-02` & `P1-09` & `P0-03 ①`: Live session testing:
    //     - Step 3 turn-1 forged `authorizedCapability` conflict fails closed (`validation_failed`) and NEVER enters `trustedRequestIds`;
    //     - Step 3 turn-2 valid `epistemic.request_research` opens & issues the incident permit (`permitTtlSteps: 1`, expires after Step 4);
    //     - Steps 5 AND 6 (`5 > 4` and `6 > 4`, consecutive post-TTL retries on same incident) are BOTH denied (`missing_permit`)!
    let impasseTurn = 0
    const makeImpasseObs = (stepIdx: number): AtomicSurfaceObservation => makeDummyObs({
      observationId: `imp-${stepIdx}-${++impasseTurn}`,
      surfaceHash: 'rev-imp-locked-stalled',
      url: 'https://mock.local/impasse',
      layerV2: { semantic: { 'entity:vault_door.unlocked': false } },
      visibleTextBlocks: [{ region: 'main', text: 'Vault locked' }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Push Door', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 32 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Inspect Lock', disabled: false, bbox: { x: 130, y: 10, width: 100, height: 32 } },
      ],
      diffFromPrevious: makeUiDiff(false),
    })
    let curImpObs = makeImpasseObs(0)
    let providerCalls = 0
    let modelStep = 0
    const r8ImpRawTurns: AtomicRawTurnRecord[] = []
    const impasseRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r8-impasse',
        gameId: 'r8_impasse_ttl_and_freeze',
        displayName: 'R8 Impasse TTL & Freeze',
        entryUrl: 'https://mock.local/impasse',
        goal: 'Unlock vault.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'unlock-vault',
          title: 'Unlock Vault',
          advanceWhen: { kind: 'entity_attr_equals', entityKey: 'vault_door', attr: 'unlocked', expected: true },
          maxStepsBudget: 12,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curImpObs,
        executeAction: async () => {
          modelStep += 1
          curImpObs = makeImpasseObs(modelStep)
          return { dispatched: true, actionSummary: 'click Push Door', afterObservation: curImpObs, evidenceRefs: [`ev-imp-${modelStep}`] }
        },
      },
      externalHypothesisProvider: async () => {
        providerCalls += 1
        return {
          status: 'hypotheses_staged',
          hypotheses: [],
        }
      },
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        r8ImpRawTurns.push(turn)
      },
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.role !== 'strategist') {
            return { requestId: inv.requestId, adapterId: 'imp-m', model: 'mock', output: '{}', latencyMs: 1 }
          }
          const stepNum = Number(/:step-(\d+):/.exec(inv.requestId)?.[1] ?? '1')
          const turnNum = Number(/:turn-(\d+)$/.exec(inv.requestId)?.[1] ?? '0')
          if (stepNum === 3 && turnNum === 0) {
            return {
              requestId: inv.requestId,
              adapterId: 'imp-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: { capability: 'search', authorizedCapability: 'epistemic.consult', query: 'bad' },
                rationale: 'Attempt conflicting authorizedCapability alias.',
              }),
              latencyMs: 1,
            }
          }
          if (stepNum === 3 && turnNum === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'imp-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: { query: 'legit permit issuance' },
                rationale: 'Legitimate permit issuance.',
              }),
              latencyMs: 1,
            }
          }
          if ((stepNum === 5 || stepNum === 6) && turnNum === 0) {
            return {
              requestId: inv.requestId,
              adapterId: 'imp-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'epistemic.request_research',
                input: { query: `expired retry step ${stepNum}` },
                rationale: 'Retry after TTL expired.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'imp-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'push' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 6,
      campaignMode: true,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: {
          mode: 'on_impasse',
          capabilities: ['epistemic.search'],
          persistVerifiedKnowledge: true,
          permitTtlSteps: 1,
          escalationCooldownSteps: 1,
        },
      }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
    })
    // Exactly 1 valid provider call on Step 3 turn-2; Step 3 turn-1 forged capability was rejected,
    // AND BOTH Step 5 AND Step 6 consecutive post-TTL retries were denied (`missing_permit`)!
    expect(providerCalls).toBe(1)
    expect(r8ImpRawTurns.find(t => t.stepIndex === 3)?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"validation_failed"')
    expect(r8ImpRawTurns.find(t => t.stepIndex === 5)?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"missing_permit"')
    expect(r8ImpRawTurns.find(t => t.stepIndex === 6)?.toolScratchpad.join('\n') ?? '').toContain('"skippedReason":"missing_permit"')
    expect(impasseRes.campaignContinuationState).toBeDefined()

    // (c) `P0-02 ⑤`: `forkKernelContinuationSnapshot` mints distinct branches with fresh CSPRNG `opaqueNamespace` so BOTH Branch A and Branch B restore cleanly!
    const forkBranchA = forkKernelContinuationSnapshot(impasseRes.campaignContinuationState!)
    const forkBranchB = forkKernelContinuationSnapshot(impasseRes.campaignContinuationState!)
    expect(forkBranchA.opaqueNamespace).toBeDefined()
    expect(forkBranchB.opaqueNamespace).toBeDefined()
    expect(forkBranchA.opaqueNamespace).not.toBe(forkBranchB.opaqueNamespace)
    const runBranchFromFork = async (forked: typeof impasseRes.campaignContinuationState) => runAtomicGameAgentSession({
      profile: {
        profileId: 'r8-fork-branch',
        gameId: 'r8_impasse_ttl_and_freeze',
        displayName: 'R8 Fork Branch',
        entryUrl: 'https://mock.local/impasse',
        goal: 'Unlock vault.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curImpObs,
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Push Door', afterObservation: curImpObs, evidenceRefs: [] }),
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'fork-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'branch' }),
          latencyMs: 1,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      continuationState: forked,
      tuning: { promptMode: 'v3.2' },
    })
    const [branchA, branchB] = await Promise.all([
      runBranchFromFork(forkBranchA),
      runBranchFromFork(forkBranchB),
    ])
    expect(branchA.steps).toBe(1)
    expect(branchB.steps).toBe(1)

    // (d) `P0-03 ①`: Step `t+1` newly written rule `step2_late_rule` CANNOT borrow Step `t`'s `verifiedExecutionEvidence`!
    let tStep = 0
    let latchOpened = false
    const makeLatchObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `latch-${++tStep}`,
      surfaceHash: `rev-latch-${latchOpened ? 'open' : 'shut'}-${tStep}`,
      url: 'https://mock.local/latch',
      layerV2: { semantic: { 'entity:iron_latch.opened': latchOpened } },
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Flip Latch', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 32 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Inspect Latch', disabled: false, bbox: { x: 130, y: 10, width: 100, height: 32 } },
      ],
      diffFromPrevious: makeUiDiff(true),
    })
    let curLatchObs = makeLatchObs()
    let latchModelStep = 0
    const freezeRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r8-freeze',
        gameId: 'r8_freeze_artifacts',
        displayName: 'R8 Freeze Artifacts',
        entryUrl: 'https://mock.local/latch',
        goal: 'Open latch.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [
          { objectiveId: 'open-latch', title: 'Open Latch', advanceWhen: { kind: 'entity_attr_equals', entityKey: 'iron_latch', attr: 'opened', expected: true }, maxStepsBudget: 6 },
          { objectiveId: 'follow-up', title: 'Follow Up', advanceWhen: { kind: 'text_matches', pattern: 'NEVER' }, maxStepsBudget: 6 },
        ],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curLatchObs,
        executeAction: async () => {
          latchModelStep += 1
          if (latchModelStep === 1)
            latchOpened = true
          curLatchObs = makeLatchObs()
          return { dispatched: true, actionSummary: 'click Flip Latch', afterObservation: curLatchObs, evidenceRefs: [`ev-latch-${latchModelStep}`] }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{
          hypothesisId: 'hyp-latch-1',
          blockedGoalId: 'open-latch',
          targetPredicate: { kind: 'entity_attr_equals', entityKey: 'iron_latch', attr: 'opened', expected: true },
        }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.role !== 'strategist') {
            return { requestId: inv.requestId, adapterId: 'frz-m', model: 'mock', output: '{}', latencyMs: 1 }
          }
          const stepNum = Number(/:step-(\d+):/.exec(inv.requestId)?.[1] ?? '1')
          const turnNum = Number(/:turn-(\d+)$/.exec(inv.requestId)?.[1] ?? '0')
          if (stepNum === 1 && turnNum === 0) {
            return {
              requestId: inv.requestId,
              adapterId: 'frz-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: { query: 'latch' }, rationale: 'search' }),
              latencyMs: 1,
            }
          }
          if (stepNum === 1 && turnNum === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'frz-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.record_rule',
                input: { ruleId: 'step1_verified_rule', title: 'Step 1 Rule', summary: 'Recorded before latch opened', lifetime: 'persistent' },
                rationale: 'step1 rule',
              }),
              latencyMs: 1,
            }
          }
          if (stepNum === 2 && turnNum === 0) {
            return {
              requestId: inv.requestId,
              adapterId: 'frz-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.record_rule',
                input: { ruleId: 'step2_late_rule', title: 'Step 2 Late Rule', summary: 'Must NOT borrow Step 1 proof!', lifetime: 'persistent' },
                rationale: 'late rule',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'frz-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'flip' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      campaignMode: true,
      runPolicy: createAutonomousCampaignRunPolicy({
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 5 } },
    })
    const step1Rule = freezeRes.memoryLedgerSnapshot?.rules.step1_verified_rule
    const step2Rule = freezeRes.memoryLedgerSnapshot?.rules.step2_late_rule
    expect(step1Rule?.provenance?.verificationProofIds.length).toBe(1)
    expect(step2Rule?.provenance?.verificationProofIds ?? []).toEqual([])
    const persistedFrozen = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'r8_freeze_artifacts',
      runPolicy: createAutonomousCampaignRunPolicy({
        crossEpisodeMemory: 'read_write',
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
      sessionResult: freezeRes,
      memoryLedger: freezeRes.memoryLedgerSnapshot,
      requireKernelSealedSession: true,
      requireStrictLocalRegistry: true,
    })
    expect(persistedFrozen.rules.step1_verified_rule).toBeDefined()
    // Re-merging the SAME session result MUST NOT inflate `verifiedCount` (`P0-03 ②`)!
    const countAfterFirstMerge = persistedFrozen.rules.step1_verified_rule!.verifiedCount
    const reMergedSameSession = mergeSessionIntoPersistentMemory(persistedFrozen, {
      gameId: 'r8_freeze_artifacts',
      runPolicy: createAutonomousCampaignRunPolicy({
        crossEpisodeMemory: 'read_write',
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
      sessionResult: freezeRes,
      memoryLedger: freezeRes.memoryLedgerSnapshot,
      requireKernelSealedSession: true,
      requireStrictLocalRegistry: true,
    })
    expect(reMergedSameSession.rules.step1_verified_rule!.verifiedCount).toBe(countAfterFirstMerge)
  })

  it('m13-1-r8 r09 & r10: returns undefined on ambiguous pixel spatial identity, syncs case-variant safeAnchor atomically, isolates revoked post-restore hypotheses across continuation slices, and preserves silent baseline updates under suppressPositiveCredit', async () => {
    // (a) `P1-10 A`: Ambiguous pixel frame returns `undefined` (NEVER raw `place-*` fallback)!
    let ambMem = createGenericVisualPlaceMemory()
    ambMem = recordVisualPlace(ambMem, { meanLuminance: 100, isDarkFrame: false, perceptualHash: 'aaaaaaaaaaaaaaaa' }, 1).memory
    ambMem = recordVisualPlace(ambMem, { meanLuminance: 100, isDarkFrame: false, perceptualHash: 'aaaaaaaaaaaaaaab' }, 2).memory
    const ambSpatial = resolveCanonicalSpatialLocationIdentity({
      observation: makeDummyObs({
        surfaceMode: 'pixel',
        frameMetrics: { meanLuminance: 100, isDarkFrame: false, perceptualHash: 'aaaaaaaaaaaaaaaa' },
        layerV2: { sceneKey: 'place-stale-fallback' },
      }),
      placeMemory: ambMem,
      knownPlaceAmbiguous: true,
      tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
    })
    expect(ambSpatial).toBeUndefined()

    // Case-variant `safeAnchor: true` in Scene A overwritten by `safeanchor: false` in Scene B atomically updates key & meta!
    let anchorTable = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'camp_beacon',
      sceneKey: 'scene_a',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { safeAnchor: true },
      stepIndex: 1,
    })
    expect(hasVerifiedSafeAnchorEvidence(makeDummyObs(), anchorTable, 'scene_a')).toBe(true)
    anchorTable = upsertEntityRecord(anchorTable, {
      entityKey: 'camp_beacon',
      sceneKey: 'scene_b',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { safeanchor: false },
      stepIndex: 2,
    })
    expect(hasVerifiedSafeAnchorEvidence(makeDummyObs(), anchorTable, 'scene_a')).toBe(false)
    expect(hasVerifiedSafeAnchorEvidence(makeDummyObs(), anchorTable, 'scene_b')).toBe(false)

    // (b) `P1-10 C`: Continuation slice exported AFTER restoring over a staged hypothesis MUST NOT re-inject the revoked
    //     hypothesis into `activeExternalHypothesisIds` — local writes in Slice 2 keep `origin: 'local_inference'`!
    let sliceObsSeq = 0
    const makeSliceObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `sl-${++sliceObsSeq}`,
      surfaceHash: `rev-sl-${sliceObsSeq}`,
      url: 'https://mock.local/slice-revoke',
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Wait', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 30 } }],
      diffFromPrevious: makeUiDiff(true),
    })
    let s1Turn = 0
    const slice1 = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r8-sl1',
        gameId: 'r8_slice_revoke_clean',
        displayName: 'R8 Slice 1 Revoke',
        entryUrl: 'https://mock.local/slice-revoke',
        goal: 'Stay clean after restore.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{ objectiveId: 'g-sl', title: 'Stay clean', advanceWhen: { kind: 'text_matches', pattern: 'NEVER' }, maxStepsBudget: 6 }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'], checkpoint: { slots: 'unbounded' } },
        observe: async () => makeSliceObs(),
        checkpoint: async () => ({ slotId: 'cp-sl' }),
        restore: async () => ({ observation: makeSliceObs() }),
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Wait', afterObservation: makeSliceObs(), evidenceRefs: [] }),
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{ hypothesisId: 'hyp-revoked-in-slice1', blockedGoalId: 'g-sl', targetPredicate: { kind: 'text_matches', pattern: 'NEVER' } }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          s1Turn += 1
          if (s1Turn === 1)
            return { requestId: inv.requestId, adapterId: 's1', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { slotId: 'cp-sl', label: 'cp' }, rationale: 'cp' }), latencyMs: 1 }
          if (s1Turn === 2)
            return { requestId: inv.requestId, adapterId: 's1', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: {}, rationale: 'stage' }), latencyMs: 1 }
          if (s1Turn === 3)
            return { requestId: inv.requestId, adapterId: 's1', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-sl', reason: 'revoke' }, rationale: 'restore' }), latencyMs: 1 }
          return { requestId: inv.requestId, adapterId: 's1', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'act' }), latencyMs: 1 }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      runPolicy: createAutonomousCampaignRunPolicy({
        checkpoint: 'exploration',
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 5 } },
    })
    let s2Turn = 0
    const slice2 = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r8-sl2',
        gameId: 'r8_slice_revoke_clean',
        displayName: 'R8 Slice 2 Clean',
        entryUrl: 'https://mock.local/slice-revoke',
        goal: 'Stay clean after restore.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'], checkpoint: { slots: 'unbounded' } },
        observe: async () => makeSliceObs(),
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Wait', afterObservation: makeSliceObs(), evidenceRefs: [] }),
      },
      modelAdapter: {
        invoke: async (inv) => {
          s2Turn += 1
          if (s2Turn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 's2',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.record_rule',
                input: { ruleId: 'post_restore_clean_rule', title: 'Clean Local Rule', summary: 'Should remain local_inference', lifetime: 'persistent' },
                rationale: 'record local',
              }),
              latencyMs: 1,
            }
          }
          return { requestId: inv.requestId, adapterId: 's2', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'act' }), latencyMs: 1 }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      continuationState: slice1.campaignContinuationState,
      runPolicy: createAutonomousCampaignRunPolicy({
        checkpoint: 'exploration',
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
    })
    expect(slice2.memoryLedgerSnapshot?.rules.post_restore_clean_rule?.provenance?.origin).toBe('local_inference')

    // (c) `P1-10 D`: `detectCertifiedMacroMilestone` with BOTH `updateBaselineWithoutCredit: true` AND `suppressPositiveCredit: true`:
    //     - When `isHardFailure: false`: updates `maxVerifiedObjectiveScore` silently with `certifiedMilestoneKey: undefined`;
    //     - When `isHardFailure: true`: NEVER updates `maxVerifiedObjectiveScore`!
    const hbInit = createInitialHeartbeatTrackerState(10)
    const silentMaint = detectCertifiedMacroMilestone({
      tracker: hbInit,
      stepIndex: 1,
      objectiveScoreAfter: 25,
      updateBaselineWithoutCredit: true,
      suppressPositiveCredit: true,
      isHardFailure: false,
    })
    expect(silentMaint.certifiedMilestoneKey).toBeUndefined()
    expect(silentMaint.tracker.maxVerifiedObjectiveScore).toBe(25)

    const hardFail = detectCertifiedMacroMilestone({
      tracker: hbInit,
      stepIndex: 1,
      objectiveScoreAfter: 25,
      updateBaselineWithoutCredit: true,
      suppressPositiveCredit: true,
      isHardFailure: true,
    })
    expect(hardFail.certifiedMilestoneKey).toBeUndefined()
    expect(hardFail.tracker.maxVerifiedObjectiveScore).toBe(10)
  })

  it('m13-1-final: closes all 10 Tier-A production defects (stale all eviction, hyphenated channel meta, v2 HMAC fields, restore historical/revoked proof isolation, A->B->A version receipts, H1->H2 active cleanup, safeanchor:false cache eviction, winning pending instance & strict lease tighten, atomic affordance order & failed provider rejection, single-char Unicode & NFC options)', async () => {
    // 1. `P0-01 ①`: `all(stale_eq, fresh_leaf)` MUST NOT produce `newlySatisfied: true` OR complete an active objective!
    let staleBefore = upsertEntityRecord(createGenericEntityTable(), {
      entityKey: 'seal_a',
      kind: 'door',
      sceneKey: 'crypt',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { lit: true },
      stepIndex: 1,
    })
    staleBefore = upsertEntityRecord(staleBefore, {
      entityKey: 'lever_b',
      kind: 'door',
      sceneKey: 'crypt',
      sceneScoped: true,
      observedPhase: 'before',
      attributeOrigin: 'world_observed',
      attrs: { pulled: false },
      stepIndex: 5,
    })
    const staleAfter = upsertEntityRecord(staleBefore, {
      entityKey: 'lever_b',
      kind: 'door',
      sceneKey: 'crypt',
      sceneScoped: true,
      observedPhase: 'after',
      attributeOrigin: 'world_observed',
      attrs: { pulled: true },
      stepIndex: 5,
    })
    const staleAllPred = {
      kind: 'all' as const,
      predicates: [
        { kind: 'entity_attr_equals' as const, entityKey: 'seal_a', attr: 'lit', expected: true },
        { kind: 'entity_attr_equals' as const, entityKey: 'lever_b', attr: 'pulled', expected: true },
      ],
    }
    const staleTree = createObjectiveTreeState({
      rootGoal: 'Open crypt',
      initialSubgoals: [{ objectiveId: 'crypt-all', title: 'Crypt All', advanceWhen: staleAllPred, maxStepsBudget: 8 }],
    })
    const staleAdvance = advanceObjectiveTreeOnStep(
      staleTree,
      { observation: makeDummyObs(), currentSceneKey: 'crypt', entityTable: staleAfter, currentStepIndex: 5, requireWorldObservedEntities: true },
      5,
      {
        beforeEvalCtx: { observation: makeDummyObs(), currentSceneKey: 'crypt', entityTable: staleBefore, currentStepIndex: 5, requireWorldObservedEntities: true },
        dispatched: true,
        uiChanged: true,
      },
    )
    expect(staleAdvance.advancedObjectiveIds).toEqual([])
    expect(staleAdvance.tree.subgoals[0]?.status).toBe('active')

    // 2. `P0-01 ②`: Hyphenated resource channel `fuel-main` normalizes identically to `entity-table.ts` (`resource_channel_fuel_main`)!
    const hyphenCoord = createCampaignCoordinatorState({ campaignId: 'final-hyphen', rootIntent: 'Check fuel-main', maxCampaignActions: 8 })
    hyphenCoord.resources = [{
      channelId: 'fuel-main',
      ownerKey: 'party',
      role: 'survival',
      unitKey: 'liters',
      estimate: { lower: 60, upper: 60, capacity: 100, confidence: 1 },
      refreshScope: 'campaign',
      depletionEffect: 'terminal_risk',
      evidenceRefs: ['ev-h0'],
      lastObservedAt: 0,
    }]
    let hObsSeq = 0
    const mkHyphenObs = (sem: Record<string, number>): AtomicSurfaceObservation => makeDummyObs({
      observationId: `hy-${++hObsSeq}`,
      surfaceHash: `rev-hy-${hObsSeq}`,
      url: 'https://mock.local/hy',
      layerV2: { semantic: sem },
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Refuel', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Check', disabled: false, bbox: { x: 120, y: 10, width: 90, height: 30 } },
      ],
      diffFromPrevious: makeUiDiff(true),
    })
    let curHyObs = mkHyphenObs({ 'resource:fuel-main.current': 60, 'resource:fuel-main.capacity': 100 })
    const hyphenRes = await runAtomicGameAgentSession({
      profile: { profileId: 'f-hy', gameId: 'final_hyphen_res', displayName: 'Hyphen', entryUrl: 'https://mock.local/hy', goal: 'Refuel', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curHyObs,
        executeAction: async () => {
          curHyObs = mkHyphenObs({ 'resource:fuel-main.current': 90, 'resource:fuel-main.capacity': 100 })
          return { dispatched: true, actionSummary: 'click Refuel', afterObservation: curHyObs, evidenceRefs: ['ev-hy-1'] }
        },
      },
      initialCampaignState: hyphenCoord,
      modelAdapter: {
        invoke: async inv => ({ requestId: inv.requestId, adapterId: 'hy-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'refuel' }), latencyMs: 1 }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    const fuelMainMeta = hyphenRes.entityTableSnapshot?.entities.resource_channel_fuel_main?.worldObservedMeta
    expect(fuelMainMeta?.currentvalue?.observedAtStep).toBe(1)
    expect(fuelMainMeta?.currentvalue?.observedPhase).toBe('after')
    expect(fuelMainMeta?.recovered?.observedAtStep).toBe(1)
    expect(fuelMainMeta?.recovered?.observedPhase).toBe('after')

    // 3. `P0-02 ①`: `computePersistentPayloadIntegritySha256` covers `crossEpisodePriorsJson`, `episodeCount`, and `updatedAt`!
    const basePayload = createEmptyPersistentGameMemory('final_hmac_game')
    const h0 = computePersistentPayloadIntegritySha256(basePayload)
    expect(computePersistentPayloadIntegritySha256({ ...basePayload, crossEpisodePriorsJson: '{"v":1}' })).not.toBe(h0)
    expect(computePersistentPayloadIntegritySha256({ ...basePayload, episodeCount: basePayload.episodeCount + 1 })).not.toBe(h0)
    expect(computePersistentPayloadIntegritySha256({ ...basePayload, updatedAt: '2026-12-15T00:00:00.000Z' })).not.toBe(h0)

    // 4. `P0-02 ③` & `P1-10 C`: Checkpoint restore NEVER revokes prior-episode step-50 historical proof; revoking Proof A
    //    NEVER poisons subsequent valid Proof B; AND verifying H1 clears H1 from `activeExternalHypothesisIds` so H2 verifies cleanly!
    let seqRun = 0
    let gate1Open = false
    let gate2Open = false
    const mkDualObs = (): AtomicSurfaceObservation => makeDummyObs({
      observationId: `dual-${++seqRun}`,
      surfaceHash: `rev-dual-${gate1Open ? 1 : 0}-${gate2Open ? 1 : 0}-${seqRun}`,
      url: 'https://mock.local/dual',
      layerV2: { semantic: { 'entity:gate_one.open': gate1Open, 'entity:gate_two.open': gate2Open } },
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Open Gate 1', disabled: false, bbox: { x: 10, y: 10, width: 110, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Open Gate 2', disabled: false, bbox: { x: 140, y: 10, width: 110, height: 30 } },
      ],
      diffFromPrevious: makeUiDiff(true),
    })
    let curDual = mkDualObs()
    let provIdx = 0
    const dualH1H2Res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'f-h1h2',
        gameId: 'final_h1_h2_and_revoke',
        displayName: 'Final H1->H2 & Revoke',
        entryUrl: 'https://mock.local/dual',
        goal: 'Open both gates.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [
          { objectiveId: 'g-one', title: 'Open Gate 1', advanceWhen: { kind: 'entity_attr_equals', entityKey: 'gate_one', attr: 'open', expected: true }, maxStepsBudget: 6 },
          { objectiveId: 'g-two', title: 'Open Gate 2', advanceWhen: { kind: 'entity_attr_equals', entityKey: 'gate_two', attr: 'open', expected: true }, maxStepsBudget: 6 },
        ],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'], checkpoint: { slots: 'unbounded' } },
        observe: async () => curDual,
        checkpoint: async () => ({ slotId: 'cp-dual' }),
        restore: async () => {
          gate1Open = false
          curDual = mkDualObs()
          return { observation: curDual }
        },
        executeAction: async ({ action: act }) => {
          if (act.op === 'click' && act.ref === 'e1')
            gate1Open = true
          if (act.op === 'click' && act.ref === 'e2')
            gate2Open = true
          curDual = mkDualObs()
          return { dispatched: true, actionSummary: `click ${act.op === 'click' ? act.ref : ''}`, afterObservation: curDual, evidenceRefs: [`ev-d-${seqRun}`] }
        },
      },
      externalHypothesisProvider: async (req) => {
        provIdx += 1
        if (provIdx === 1) {
          return {
            status: 'hypotheses_staged',
            hypotheses: [{ hypothesisId: 'hyp-a-to-revoke', blockedGoalId: req.blockedGoalId, targetPredicate: { kind: 'entity_attr_equals', entityKey: 'gate_one', attr: 'open', expected: true } }],
          }
        }
        if (provIdx === 2) {
          return {
            status: 'hypotheses_staged',
            hypotheses: [{ hypothesisId: 'hyp-h1-survive', blockedGoalId: req.blockedGoalId, targetPredicate: { kind: 'entity_attr_equals', entityKey: 'gate_one', attr: 'open', expected: true } }],
          }
        }
        return {
          status: 'hypotheses_staged',
          hypotheses: [{ hypothesisId: 'hyp-h2-independent', blockedGoalId: req.blockedGoalId, targetPredicate: { kind: 'entity_attr_equals', entityKey: 'gate_two', attr: 'open', expected: true } }],
        }
      },
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.role !== 'strategist')
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: '{}', latencyMs: 1 }
          const s = Number(/:step-(\d+):/.exec(inv.requestId)?.[1] ?? '1')
          const t = Number(/:turn-(\d+)$/.exec(inv.requestId)?.[1] ?? '0')
          // Step 1: save checkpoint -> stage hyp-a -> record rule_a -> open gate 1 (Proof A minted on epoch 0!)
          if (s === 1 && t === 0)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { slotId: 'cp-dual', label: 'before' }, rationale: 'cp' }), latencyMs: 1 }
          if (s === 1 && t === 1)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: { query: 'a' }, rationale: 'a' }), latencyMs: 1 }
          if (s === 1 && t === 2)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'memory.record_rule', input: { ruleId: 'rule_a_revoked', title: 'Rule A', summary: 'Will be revoked', lifetime: 'persistent' }, rationale: 'ra' }), latencyMs: 1 }
          if (s === 1)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'g1' }), latencyMs: 1 }
          // Step 2: restore checkpoint (revokes Proof A!) -> stage H1 -> record rule_h1 -> open gate 1 (Proof H1 minted!)
          if (s === 2 && t === 0)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-dual', reason: 'rollback_a' }, rationale: 'restore' }), latencyMs: 1 }
          if (s === 2 && t === 1)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: { query: 'h1' }, rationale: 'h1' }), latencyMs: 1 }
          if (s === 2 && t === 2)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'memory.record_rule', input: { ruleId: 'rule_h1_valid', title: 'Rule H1', summary: 'Verified H1 rule', lifetime: 'persistent' }, rationale: 'rh1' }), latencyMs: 1 }
          if (s === 2)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'g1' }), latencyMs: 1 }
          // Step 3: H1 is now closed out of `activeExternalHypothesisIds` -> stage H2 -> record rule_h2 -> open gate 2 (Proof H2 minted independently!)
          if (s === 3 && t === 0)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: { query: 'h2' }, rationale: 'h2' }), latencyMs: 1 }
          if (s === 3 && t === 1)
            return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'memory.record_rule', input: { ruleId: 'rule_h2_independent', title: 'Rule H2', summary: 'Verified H2 rule without H1 ancestor', lifetime: 'persistent' }, rationale: 'rh2' }), latencyMs: 1 }
          return { requestId: inv.requestId, adapterId: 'd-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'g2' }), latencyMs: 1 }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      campaignMode: true,
      runPolicy: createAutonomousCampaignRunPolicy({
        checkpoint: 'exploration',
        crossEpisodeMemory: 'read_write',
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 6 } },
    })
    const mergedAfterRevoke = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'final_h1_h2_and_revoke',
      sessionResult: dualH1H2Res,
      memoryLedger: dualH1H2Res.memoryLedgerSnapshot,
      requireKernelSealedSession: true,
      requireStrictLocalRegistry: true,
      runPolicy: createAutonomousCampaignRunPolicy({
        crossEpisodeMemory: 'read_write',
        epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
      }),
    })
    // Revoked Proof A did NOT poison Proof H1, AND verified H1 did NOT poison independent H2!
    expect(mergedAfterRevoke.rules.rule_a_revoked).toBeUndefined()
    expect(mergedAfterRevoke.rules.rule_h1_valid).toBeDefined()
    expect(mergedAfterRevoke.rules.rule_h2_independent).toBeDefined()
    expect(mergedAfterRevoke.rules.rule_h2_independent?.provenance?.externalAncestorIds?.length).toBe(1)

    // 5. `P0-03`: Cross-version `v1(A) -> v2(B) -> v3(A)` does NOT inherit `v1`'s receipts, AND `recordMacroOutcome` uses explicit `stepIndex`/`receiptId`!
    const v1Base = createEmptyPersistentGameMemory('final_aba_game')
    v1Base.rules.aba_rule = {
      ruleId: 'aba_rule',
      title: 'Title A',
      summary: 'Summary A',
      sourceRef: 'step:1',
      lifetime: 'persistent',
      verifiedCount: 5,
      learnedAt: '2026-12-14T00:00:00.000Z',
      provenance: {
        origin: 'local_inference',
        derivedFrom: ['step:1'],
        verificationProofIds: [],
        contentVersion: 1,
        verificationReceiptIds: ['r1', 'r2', 'r3', 'r4', 'r5'],
      },
    }
    const v3Ledger = upsertLearnedRule(createGenericMemoryLedger(), {
      ruleId: 'aba_rule',
      title: 'Title A',
      summary: 'Summary A',
      sourceRef: 'step:9',
      lifetime: 'persistent',
      provenance: {
        origin: 'local_inference',
        derivedFrom: ['step:9'],
        verificationProofIds: [],
        contentVersion: 3,
        verificationReceiptIds: ['r-v3-only'],
      },
    })
    const mergedAba = mergeSessionIntoPersistentMemory(v1Base, {
      gameId: 'final_aba_game',
      memoryLedger: v3Ledger,
      registeredLocalProvenanceIds: new Set(['step:1', 'step:9']),
    })
    expect(mergedAba.rules.aba_rule?.provenance?.contentVersion).toBe(3)
    expect(mergedAba.rules.aba_rule?.verifiedCount).toBe(1)

    let macLedger = upsertLearnedMacro(createGenericMemoryLedger(), {
      macroId: 'm-1',
      name: 'Dash',
      description: 'Dash forward',
      steps: [{ op: 'press_key', key: 'right' }],
      provenance: { origin: 'local_inference', derivedFrom: ['step:1'], verificationProofIds: [] },
    })
    macLedger = recordMacroOutcome(macLedger, 'm-1', true, { stepIndex: 4, receiptId: 'sess-A:macro-use:m-1:s4' })
    macLedger = recordMacroOutcome(macLedger, 'm-1', true, { stepIndex: 4, receiptId: 'sess-B:macro-use:m-1:s4' })
    expect(macLedger.macros['m-1']?.provenance?.usageReceiptIds).toEqual(['sess-A:macro-use:m-1:s4', 'sess-B:macro-use:m-1:s4'])
    expect(macLedger.macros['m-1']?.usageCount).toBe(2)

    // 6. `P1-10 A`: Explicit `safeanchor:false` evicts cached scene from `knownSafeAnchorKeys`!
    let anchorEvictStep = 0
    const mkAnchorObs = (safeVal: boolean): AtomicSurfaceObservation => makeDummyObs({
      observationId: `anc-${++anchorEvictStep}`,
      surfaceHash: `rev-anc-${safeVal}-${anchorEvictStep}`,
      url: 'https://mock.local/sanctuary',
      layerV2: { semantic: { 'entity:altar.safeanchor': safeVal } },
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Rest', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Leave', disabled: false, bbox: { x: 120, y: 10, width: 90, height: 30 } },
      ],
      diffFromPrevious: makeUiDiff(true),
    })
    let curAncObs = mkAnchorObs(true)
    const anchorEvictRes = await runAtomicGameAgentSession({
      profile: { profileId: 'f-anc', gameId: 'final_safeanchor_evict', displayName: 'SafeAnchor Evict', entryUrl: 'https://mock.local/sanctuary', goal: 'Test', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curAncObs,
        executeAction: async () => {
          curAncObs = mkAnchorObs(false)
          return { dispatched: true, actionSummary: 'click Rest', afterObservation: curAncObs, evidenceRefs: ['ev-anc'] }
        },
      },
      modelAdapter: {
        invoke: async inv => ({ requestId: inv.requestId, adapterId: 'anc-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'rest' }), latencyMs: 1 }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(anchorEvictRes.campaignStateSnapshot?.knownSafeAnchorKeys).toEqual([])

    // 7. `P1-02 & P1-05`: Duplicate-ID pending nodes pick exact winning instance B (not stalled A), AND looser ledger (horizon 8) never relaxes exhausted `savedLease` (horizon 3, spent 3)!
    const looseLedgerSpec = {
      objectiveId: 'bm-tight',
      objectiveInstanceId: 'objinst:bm-tight:1',
      title: 'Tight Lease BM',
      advanceWhen: { kind: 'text_matches' as const, pattern: 'NEVER' },
      maxStepsBudget: 8,
      status: 'suspended' as const,
      stepsSpent: 3,
      leaseHorizonSteps: 3,
      stepsSinceLastRenewal: 3,
    }
    const tightScopeKey = resolveCanonicalObjectiveSpecScopeKey({ spec: looseLedgerSpec })
    const resumedTight = resumeSuspendedSubgoal(
      { rootGoal: 'G', revision: 1, subgoals: [looseLedgerSpec] },
      {
        objectiveId: 'bm-tight',
        stepIndex: 5,
        savedLease: {
          stepsSinceLastRenewal: 3,
          leaseHorizonSteps: 3,
          stalled: false,
        },
        leaseLedgerByScopeKey: {
          [tightScopeKey]: {
            leaseScopeKey: tightScopeKey,
            cumulativeActiveSteps: 0,
            stepsSinceLastRenewal: 0,
            leaseHorizonSteps: 8,
            leaseExtensionsCount: 0,
            effectiveMaxActiveSteps: 8,
            stalled: false,
          },
        },
      },
    )
    expect(resumedTight.resumedNode).toBeUndefined()

    const dupPendingA = {
      objectiveId: 'dup-pend',
      objectiveInstanceId: 'objinst:dup-pend:stalled-A',
      title: 'Dup Stalled A',
      targetSceneKey: 'room_stalled',
      advanceWhen: { kind: 'scene_matches' as const, prefixOrExact: 'room_stalled' },
      maxStepsBudget: 4,
      status: 'pending' as const,
      stepsSpent: 0,
    }
    const dupPendingB = {
      objectiveId: 'dup-pend',
      objectiveInstanceId: 'objinst:dup-pend:valid-B',
      title: 'Dup Valid B',
      targetSceneKey: 'room_valid',
      advanceWhen: { kind: 'scene_matches' as const, prefixOrExact: 'room_valid' },
      maxStepsBudget: 8,
      status: 'pending' as const,
      stepsSpent: 0,
    }
    const dupStalledScope = resolveCanonicalObjectiveSpecScopeKey({ spec: dupPendingA })
    const dupCoord = createCampaignCoordinatorState({ campaignId: 'final-dup-pend', rootIntent: 'Pick B', maxCampaignActions: 12 })
    dupCoord.leaseLedgerByScopeKey[dupStalledScope] = {
      leaseScopeKey: dupStalledScope,
      cumulativeActiveSteps: 4,
      stepsSinceLastRenewal: 4,
      leaseHorizonSteps: 4,
      leaseExtensionsCount: 0,
      effectiveMaxActiveSteps: 4,
      stalled: true,
    }
    const dupObs = makeDummyObs({
      observationId: 'dup-obs',
      surfaceHash: 'rev-dup',
      url: 'https://mock.local/dup',
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Go', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Wait', disabled: false, bbox: { x: 120, y: 10, width: 90, height: 30 } },
      ],
    })
    const dupPendRes = await runAtomicGameAgentSession({
      profile: { profileId: 'f-dup', gameId: 'final_dup_pending', displayName: 'Dup Pending', entryUrl: 'https://mock.local/dup', goal: 'Pick B', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => dupObs,
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: dupObs, evidenceRefs: [] }),
      },
      initialCampaignState: dupCoord,
      initialObjectiveTree: { rootGoal: 'Pick B', revision: 1, subgoals: [dupPendingA, dupPendingB] },
      modelAdapter: {
        invoke: async inv => ({ requestId: inv.requestId, adapterId: 'dup-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'go' }), latencyMs: 1 }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      tuning: { promptMode: 'v3.2' },
    })
    expect(dupPendRes.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveInstanceId === 'objinst:dup-pend:valid-B')?.status).toBe('active')
    expect(dupPendRes.objectiveTreeSnapshot?.subgoals.find(n => n.objectiveInstanceId === 'objinst:dup-pend:stalled-A')?.status).toBe('abandoned')

    // 8. `P1-06 & P1-09`: Reverse-ordered `after` affordance probes `(effectId=Y, subjectEntityId=B)` preserve BOTH `(B, Y)` atomically,
    //    AND `failed` provider response NEVER registers request or stages hypotheses!
    let affStep = 0
    const mkAffObs = (sem: Record<string, string>): AtomicSurfaceObservation => makeDummyObs({
      observationId: `aff-${++affStep}`,
      surfaceHash: `rev-aff-${affStep}`,
      url: 'https://mock.local/aff',
      layerV2: { semantic: sem },
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Operate', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Scan', disabled: false, bbox: { x: 120, y: 10, width: 90, height: 30 } },
      ],
      diffFromPrevious: makeUiDiff(true),
    })
    let curAffObs = mkAffObs({
      'affordance:click Operate.subjectEntityId': 'panel_a',
      'affordance:click Operate.effectId': 'eff:old_x',
    })
    const affSceneKey = computeDomSceneScopeKey(curAffObs)
    let failProvTurn = 0
    const affAndFailProvRes = await runAtomicGameAgentSession({
      profile: { profileId: 'f-aff', gameId: 'final_aff_and_fail_prov', displayName: 'Aff & Fail Prov', entryUrl: 'https://mock.local/aff', goal: 'Operate', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curAffObs,
        executeAction: async () => {
          // Reverse key order: `effectId` BEFORE `subjectEntityId`!
          curAffObs = mkAffObs({
            'affordance:click Operate.effectId': 'eff:new_y',
            'affordance:click Operate.subjectEntityId': 'panel_b',
          })
          return { dispatched: true, actionSummary: 'click Operate', afterObservation: curAffObs, evidenceRefs: ['ev-aff-1'] }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'failed',
        hypotheses: [{ hypothesisId: 'hyp-from-failed-provider', targetPredicate: { kind: 'text_matches', pattern: 'ANY' } }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          failProvTurn += 1
          if (failProvTurn === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'aff-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: { query: 'fail' }, rationale: 'fail' }),
              latencyMs: 1,
            }
          }
          return { requestId: inv.requestId, adapterId: 'aff-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'op' }), latencyMs: 1 }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      runPolicy: createAutonomousCampaignRunPolicy({ epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true } }),
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
    })
    const finalBinding = resolveStateGraphActionBinding(affAndFailProvRes.stateGraphSnapshot, affSceneKey, 'click Operate')
    expect(finalBinding?.subjectEntityId).toBe('panel_b')
    expect(finalBinding?.effectFingerprint).toBe('eff:new_y')
    expect(affAndFailProvRes.knownExternalHypothesisIds ?? []).not.toContain('hyp-from-failed-provider')
    expect(affAndFailProvRes.trustedRequestIds ?? []).toEqual([])

    // 9. `P1-07`: Single-char Unicode `'क'` / `'钥'` in prereq version & lead anchor, NFC option signatures, and disabled `inDialog` exclusion!
    const singleCharTable = upsertEntityRecord(createGenericEntityTable(), { entityKey: 'क', kind: 'item', label: 'क', attrs: { held: true }, stepIndex: 1 })
    expect(computePrerequisiteStateVersion(singleCharTable, ['क'])).not.toBe(DEFAULT_PREREQ_STATE_VERSION)
    expect(canResolveLeadWithCertifiedSubgoal(
      { leadId: 'l-single', kind: 'locked_obstacle', title: 'Single Char', subjectId: '门', objectiveId: 'obj-single', evidenceQuote: '门', status: 'active', priority: 5, attempts: 0, createdAtStep: 1, updatedAtStep: 1 },
      {
        objectiveId: 'obj-single',
        title: 'Open 门',
        advanceWhen: { kind: 'entity_attr_equals', entityKey: '门', attr: 'open', expected: true },
        maxStepsBudget: 4,
        status: 'completed',
        stepsSpent: 1,
        completionProof: { kind: 'entity_attr_equals', satisfied: true, newlySatisfied: true, strongProof: true, subjectKey: '门', subjectValue: '门', matchedChildren: [] },
      },
    )).toBe(true)
    const nfcTomb = createMilestoneTombstone({
      milestoneId: 'ms-nfc',
      timelineEpoch: 0,
      subjectFingerprint: 'entity_subj:npc_cafe',
      effectFingerprint: 'eff:talk',
      subjectSceneKey: 'plaza',
      subjectEntityId: 'npc_cafe',
      baselineOptionSignatures: ['caf\u00E9'],
      baselineOptionsKnown: true,
      verifiedAtStep: 1,
    })
    expect(evaluateMilestoneTombstoneSuppression({
      tombstones: [nfcTomb],
      subjectFingerprint: 'entity_subj:npc_cafe',
      effectFingerprint: 'eff:talk',
      currentSceneKey: 'plaza',
      currentOptionsBySubjectEntityId: { npc_cafe: ['cafe\u0301'] }, // NFD equivalent of 'café'!
    }).suppressed).toBe(true)
    const disabledDialogEnum = extractObservedDialogueEnumeration(makeDummyObs({
      hasActiveDialog: true,
      layerV2: { semantic: { 'dialogue:speakerEntityId': 'npc_disabled_only' } },
      elements: [
        { ref: 'e1', source: 'dom', role: 'option', tag: 'button', name: 'Locked', inDialog: true, disabled: true, bbox: { x: 10, y: 400, width: 100, height: 30 } },
      ],
    }))
    expect(disabledDialogEnum.enumeratedSubjects.has('npc_disabled_only')).toBe(false)
  })
})
