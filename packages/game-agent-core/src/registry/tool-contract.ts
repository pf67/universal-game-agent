import type { AgentRuntimeComponentManifest } from './component-registry'

import { createAgentRuntimeComponentRegistry } from './component-registry'

export type AgentToolCapability = `tool.execute:${string}` | `tool.inspect:${string}`
export type AgentToolMutationMode = 'read_only' | 'commit'
export type AgentToolTransactionStatus
  = | 'prepared'
    | 'dispatched'
    | 'observed'
    | 'confirmed'
    | 'contradicted'
    | 'unexpected_effect'
    | 'failed'

export interface AgentPreparedToolCall {
  transactionId: string
  toolId: string
  capability: string
  mutationMode?: AgentToolMutationMode
  stateRevisionBefore?: string | number
  input: unknown
  expectedEffects: string[]
  forbiddenEffects: string[]
  evidenceRefs: string[]
  status: 'prepared'
  preparedAt: string
}

export interface AgentToolDispatchReceipt {
  transactionId: string
  toolId: string
  status: 'dispatched' | 'failed'
  dispatchedAt: string
  deliveredActions: string[]
  message?: string
  metadata?: Record<string, unknown>
  evidenceRefs: string[]
}

export interface AgentToolVerificationReceipt {
  transactionId: string
  toolId: string
  status: 'observed' | 'confirmed' | 'contradicted' | 'unexpected_effect'
  observedAt: string
  observedEffects: string[]
  unmetExpectedEffects: string[]
  unexpectedEffects: string[]
  stateRevisionAfter?: string | number
  stateMutated?: boolean
  evidenceRefs: string[]
}

export interface AgentToolInspectResult<TData = unknown> {
  requestId: string
  toolId: string
  capability: string
  inspectedAt: string
  data: TData
  stateRevisionBefore?: string | number
  stateRevisionAfter?: string | number
  stateMutated: boolean
  evidenceRefs: string[]
}

export interface AgentToolAdapter {
  prepare: (params: {
    transactionId: string
    capability: string
    input: unknown
    evidenceRefs: string[]
  }) => AgentPreparedToolCall
  execute: (
    prepared: AgentPreparedToolCall,
    signal?: AbortSignal,
  ) => Promise<AgentToolDispatchReceipt>
  verify: (params: {
    prepared: AgentPreparedToolCall
    dispatch: AgentToolDispatchReceipt
    observation: unknown
    evidenceRefs: string[]
  }) => AgentToolVerificationReceipt
  inspect?: (
    params: {
      requestId: string
      capability: string
      input: unknown
      evidenceRefs: string[]
    },
    signal?: AbortSignal,
  ) => Promise<AgentToolInspectResult>
}

export interface AgentToolAdapterRegistration {
  manifest: AgentRuntimeComponentManifest<AgentToolCapability>
  implementation: AgentToolAdapter
}

export interface AgentToolDescriptor {
  componentId: string
  capabilities: AgentToolCapability[]
  sideEffects: string[]
  preconditions: string[]
}

export interface AgentToolAdapterRegistry {
  register: (registration: AgentToolAdapterRegistration) => void
  get: (componentId: string) => AgentToolAdapterRegistration | undefined
  resolveCapability: (capability: string) => AgentToolAdapterRegistration[]
  resolveInspectCapability: (capability: string) => AgentToolAdapterRegistration[]
  listToolDescriptors: () => AgentToolDescriptor[]
  list: () => AgentToolAdapterRegistration[]
}

/**
 * Keeps tool discovery independent from orchestration. Every side effect must
 * pass through prepare, dispatch receipt, and observation-based verification.
 */
export function createAgentToolAdapterRegistry(
  initial: readonly AgentToolAdapterRegistration[] = [],
): AgentToolAdapterRegistry {
  const registry = createAgentRuntimeComponentRegistry<
    AgentToolAdapter,
    AgentToolCapability
  >()

  const register = (registration: AgentToolAdapterRegistration) => {
    if (registration.manifest.kind !== 'executor')
      throw new Error(`Tool adapter ${registration.manifest.componentId} must use kind=executor.`)
    registry.register(registration)
  }

  initial.forEach(register)

  return {
    register,
    get: componentId => registry.get(componentId),
    resolveCapability: capability => registry.resolve(agentToolCapability(capability)),
    resolveInspectCapability: capability => registry.resolve(agentToolInspectCapability(capability)),
    listToolDescriptors: () => registry.list().map(entry => ({
      componentId: entry.manifest.componentId,
      capabilities: [...entry.manifest.capabilities],
      sideEffects: [...entry.manifest.sideEffects],
      preconditions: [...entry.manifest.preconditions],
    })),
    list: () => registry.list(),
  }
}

export function agentToolCapability(capability: string): AgentToolCapability {
  const normalized = capability.trim()
  if (!normalized)
    throw new Error('Tool capability must not be empty.')
  return `tool.execute:${normalized}`
}

export function agentToolInspectCapability(capability: string): AgentToolCapability {
  const normalized = capability.trim()
  if (!normalized)
    throw new Error('Inspect tool capability must not be empty.')
  return `tool.inspect:${normalized}`
}

/**
 * Enforces the read-only inspect invariant at the tool transaction boundary:
 * a read-only call whose underlying canonical state mutated must escalate as
 * `unexpected_effect` with `read_only_inspect_mutated_state`.
 */
export function verifyToolTransactionWithMutationGuard(params: {
  prepared: AgentPreparedToolCall
  dispatch: AgentToolDispatchReceipt
  verification: AgentToolVerificationReceipt
}): AgentToolVerificationReceipt {
  const revisionChanged = params.prepared.stateRevisionBefore !== undefined
    && params.verification.stateRevisionAfter !== undefined
    && params.prepared.stateRevisionBefore !== params.verification.stateRevisionAfter
  const mutated = params.verification.stateMutated === true || revisionChanged

  if (params.prepared.mutationMode === 'read_only' && mutated) {
    return {
      ...params.verification,
      status: 'unexpected_effect',
      stateMutated: true,
      unexpectedEffects: [...new Set([
        ...params.verification.unexpectedEffects,
        'read_only_inspect_mutated_state',
      ])],
    }
  }

  if (params.verification.stateMutated === undefined && (params.prepared.stateRevisionBefore !== undefined || params.verification.stateRevisionAfter !== undefined)) {
    return {
      ...params.verification,
      stateMutated: mutated,
    }
  }

  return params.verification
}
