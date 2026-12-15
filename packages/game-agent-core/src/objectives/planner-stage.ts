import type { AgentDiagnosticAssessment } from '../contracts/diagnostics'
import type { AtomicSurfaceObservation } from '../contracts/surface'
import type { RuntimeTuning } from '../contracts/tuning'
import type { UnifiedStateGraph } from '../memory/state-graph'
import type { AgentModelAdapter } from '../registry/model-registry'
import type { ObjectiveNodeSpec, ObjectiveTreeState } from './objective-tree'

import * as v from 'valibot'

import { isPromptModeV3OrNewer } from '../contracts/tuning'
import { queryUnifiedStateGraphTopology } from '../memory/state-graph'
import { applyPlannerSubgoals, getActiveSubgoal, ObjectiveNodeSpecSchema } from './objective-tree'

export type PlannerTriggerReason
  = | 'initial_decomposition'
    | 'subgoal_budget_expired'
    | 'diagnosis_deadlock'

export const PlannerDecompositionOutputSchema = v.object({
  subgoals: v.pipe(v.array(ObjectiveNodeSpecSchema), v.minLength(1), v.maxLength(5)),
  rationale: v.optional(v.string()),
})

export interface PlannerExecutionReceipt {
  triggered: boolean
  reason?: PlannerTriggerReason
  accepted: boolean
  latencyMs: number
  subgoalIds?: string[]
  fallbackReason?: string
}

function extractFirstJsonObject(raw: string): string | undefined {
  const stripped = raw.replace(/<think>[\s\S]*?<\/think>/gi, '').trim()
  const firstBrace = stripped.indexOf('{')
  const lastBrace = stripped.lastIndexOf('}')
  if (firstBrace < 0 || lastBrace <= firstBrace)
    return undefined
  return stripped.slice(firstBrace, lastBrace + 1)
}

export function detectPlannerTrigger(params: {
  stepIndex: number
  tree: ObjectiveTreeState
  tuning: RuntimeTuning
  plannerCallsUsed: number
  lastPlannerStep?: number
  activeDiagnosis?: AgentDiagnosticAssessment
  verificationStepsOnDiagnosis: number
}): PlannerTriggerReason | undefined {
  const {
    stepIndex,
    tree,
    tuning,
    plannerCallsUsed,
    lastPlannerStep,
    activeDiagnosis,
    verificationStepsOnDiagnosis,
  } = params

  if (!isPromptModeV3OrNewer(tuning.promptMode))
    return undefined
  if (plannerCallsUsed >= tuning.budgets.maxPlannerCallsPerSession)
    return undefined
  if (
    lastPlannerStep !== undefined
    && (stepIndex - lastPlannerStep) < tuning.budgets.minStepsBetweenReplans
  ) {
    return undefined
  }

  if (stepIndex === 1 && tree.subgoals.length === 0)
    return 'initial_decomposition'

  const activeSubgoal = getActiveSubgoal(tree)
  if (activeSubgoal && activeSubgoal.stepsSpent >= activeSubgoal.maxStepsBudget)
    return 'subgoal_budget_expired'
  if (
    !activeSubgoal
    && !tree.subgoals.some(n => n.status === 'pending' || n.status === 'suspended')
    && tree.subgoals.some(n => n.status === 'abandoned')
  ) {
    return 'subgoal_budget_expired'
  }

  if (
    activeDiagnosis
    && (activeDiagnosis.status === 'open' || activeDiagnosis.status === 'checking')
    && verificationStepsOnDiagnosis >= 2
  ) {
    return 'diagnosis_deadlock'
  }

  return undefined
}

export function buildPlannerPrompts(params: {
  rootGoal: string
  reason: PlannerTriggerReason
  tree: ObjectiveTreeState
  observation: AtomicSurfaceObservation
  currentSceneKey?: string
  stateGraph: UnifiedStateGraph
  memoryDigest: string
}): { system: string, user: string } {
  const topology = queryUnifiedStateGraphTopology(params.stateGraph, params.currentSceneKey)
  const visibleTexts = params.observation.visibleTextBlocks
    .slice(0, 6)
    .map(b => `[${b.region}] ${b.text.slice(0, 140)}`)
    .join('\n')
  const elementsPreview = params.observation.elements
    .filter(e => !e.disabled && !e.inNavigation)
    .slice(0, 16)
    .map(e => `${e.ref}[${e.role}] "${e.name}"`)
    .join(', ')

  const system = [
    'You are AIRI Strategic Planner. Decompose the root goal into 1 to 4 sequential subgoals with deterministic runtime verification predicates.',
    'Output ONE strict JSON object ONLY matching:',
    '{"subgoals":[{"objectiveId":"sub-1","title":"...","maxStepsBudget":10,"advanceWhen":{"kind":"text_matches|element_present|element_absent|scene_changed_from|scene_matches|no_active_dialog|score_at_least|score_increased|entity_attr_equals|all|any",...}}],"rationale":"..."}',
    'Valid advanceWhen variants:',
    '- {"kind":"text_matches","pattern":"substring or /regex/i"}',
    '- {"kind":"element_present","nameIncludes":"..."} | {"kind":"element_absent","nameIncludes":"..."}',
    '- {"kind":"scene_changed_from","sceneKey":"<currentSceneKey>"} | {"kind":"scene_matches","prefixOrExact":"..."}',
    '- {"kind":"no_active_dialog","minStableFrames":1}',
    '- {"kind":"score_at_least","minScore":1} | {"kind":"score_increased"}',
    '- {"kind":"entity_attr_equals","entityKey":"...","attr":"held","expected":true}',
    '- {"kind":"all","predicates":[...]} | {"kind":"any","predicates":[...]}',
  ].join('\n')

  const user = [
    `Root Goal: ${params.rootGoal}`,
    `Trigger: ${params.reason} | Current Scene: ${params.currentSceneKey ?? 'unknown'}`,
    `Existing Subgoals: ${params.tree.subgoals.map(s => `${s.objectiveId}(${s.status},${s.stepsSpent}/${s.maxStepsBudget}):${s.title}`).join(' -> ') || '(none)'}`,
    topology.summaryText,
    `Working Memory:\n${params.memoryDigest.slice(0, 900)}`,
    visibleTexts ? `Visible Text:\n${visibleTexts}` : '',
    elementsPreview ? `Active Controls: ${elementsPreview}` : '',
  ].filter(Boolean).join('\n\n')

  return { system, user }
}

/**
 * Guardrail 5: Executes the debounced `Planner` role, validates every proposed
 * `ObjectiveNodeSpec` via Valibot (`advanceWhen` + `maxStepsBudget` mandatory),
 * and falls back cleanly to the existing root goal on any malformed output or error.
 */
export async function runDebouncedPlannerStage(params: {
  stepIndex: number
  rootGoal: string
  tree: ObjectiveTreeState
  tuning: RuntimeTuning
  plannerAdapter?: AgentModelAdapter
  plannerCallsUsed: number
  lastPlannerStep?: number
  activeDiagnosis?: AgentDiagnosticAssessment
  verificationStepsOnDiagnosis: number
  observation: AtomicSurfaceObservation
  currentSceneKey?: string
  stateGraph: UnifiedStateGraph
  memoryDigest: string
  requestId: string
  leaseLedgerByScopeKey?: Parameters<typeof applyPlannerSubgoals>[3] extends infer O ? (O extends { leaseLedgerByScopeKey?: infer L } ? L : never) : never
  worldlineMilestoneCount?: number
  prereqStateVersion?: string
}): Promise<{
  tree: ObjectiveTreeState
  receipt: PlannerExecutionReceipt
}> {
  if (!params.plannerAdapter) {
    return {
      tree: params.tree,
      receipt: { triggered: false, accepted: false, latencyMs: 0 },
    }
  }

  const reason = detectPlannerTrigger({
    stepIndex: params.stepIndex,
    tree: params.tree,
    tuning: params.tuning,
    plannerCallsUsed: params.plannerCallsUsed,
    lastPlannerStep: params.lastPlannerStep,
    activeDiagnosis: params.activeDiagnosis,
    verificationStepsOnDiagnosis: params.verificationStepsOnDiagnosis,
  })
  if (!reason) {
    return {
      tree: params.tree,
      receipt: { triggered: false, accepted: false, latencyMs: 0 },
    }
  }

  const started = Date.now()
  try {
    const prompts = buildPlannerPrompts({
      rootGoal: params.rootGoal,
      reason,
      tree: params.tree,
      observation: params.observation,
      currentSceneKey: params.currentSceneKey,
      stateGraph: params.stateGraph,
      memoryDigest: params.memoryDigest,
    })
    const res = await params.plannerAdapter.invoke({
      requestId: params.requestId,
      role: 'planner',
      input: prompts,
      metadata: { stepIndex: params.stepIndex, triggerReason: reason },
    })
    const latencyMs = res.latencyMs ?? (Date.now() - started)
    const rawObj = (res.output ?? (res as unknown as { text?: unknown }).text) as unknown
    const rawText = typeof rawObj === 'string'
      ? rawObj
      : (rawObj && typeof rawObj === 'object' && 'text' in rawObj && typeof (rawObj as { text?: unknown }).text === 'string'
          ? (rawObj as { text: string }).text
          : JSON.stringify(rawObj ?? ''))
    const jsonSlice = extractFirstJsonObject(rawText)
    if (!jsonSlice) {
      return {
        tree: params.tree,
        receipt: {
          triggered: true,
          reason,
          accepted: false,
          latencyMs,
          fallbackReason: 'planner_no_json_object',
        },
      }
    }

    const parsedJson: unknown = JSON.parse(jsonSlice)
    const validated = v.parse(PlannerDecompositionOutputSchema, parsedJson)
    const specs: ObjectiveNodeSpec[] = validated.subgoals
    const nextTree = applyPlannerSubgoals(params.tree, specs, params.stepIndex, {
      leaseLedgerByScopeKey: params.leaseLedgerByScopeKey,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
      prereqStateVersion: params.prereqStateVersion,
    })
    return {
      tree: nextTree,
      receipt: {
        triggered: true,
        reason,
        accepted: true,
        latencyMs,
        subgoalIds: specs.map(s => s.objectiveId),
      },
    }
  }
  catch (err) {
    return {
      tree: params.tree,
      receipt: {
        triggered: true,
        reason,
        accepted: false,
        latencyMs: Date.now() - started,
        fallbackReason: err instanceof Error ? err.message.slice(0, 160) : 'planner_invalid_schema',
      },
    }
  }
}
