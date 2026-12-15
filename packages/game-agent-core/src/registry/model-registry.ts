import type {
  AgentRuntimeComponentManifest,
  AgentRuntimeComponentRegistration,
} from './component-registry'

import { createAgentRuntimeComponentRegistry } from './component-registry'

export type AgentModelCapability = `model.invoke:${string}`

export interface AgentModelInvocation {
  requestId: string
  role: string
  input: unknown
  timeoutMs?: number
  metadata?: Record<string, unknown>
}

export interface AgentModelInvocationResult {
  requestId: string
  adapterId: string
  model?: string
  output: unknown
  latencyMs: number
  usage?: {
    inputTokens?: number
    outputTokens?: number
  }
}

export interface AgentModelHealth {
  status: 'available' | 'degraded' | 'unavailable' | 'unknown'
  checkedAt: string
  message?: string
}

export interface AgentModelAdapter {
  invoke: (
    invocation: AgentModelInvocation,
    signal?: AbortSignal,
  ) => Promise<AgentModelInvocationResult>
  checkHealth?: (signal?: AbortSignal) => Promise<AgentModelHealth>
}

export interface AgentModelAdapterRegistration {
  manifest: AgentRuntimeComponentManifest<AgentModelCapability>
  implementation: AgentModelAdapter
}

export interface AgentModelAdapterRegistry {
  register: (registration: AgentModelAdapterRegistration) => void
  get: (componentId: string) => AgentModelAdapterRegistration | undefined
  resolveRole: (role: string) => AgentModelAdapterRegistration[]
  list: () => AgentModelAdapterRegistration[]
}

/**
 * Registers model adapters by role capability (`strategist`, `executor`,
 * `planner`, `verifier`, etc.). Provider selection and fallback remain
 * orchestration-policy concerns rather than hidden adapter behavior.
 */
export function createAgentModelAdapterRegistry(
  initial: readonly AgentModelAdapterRegistration[] = [],
): AgentModelAdapterRegistry {
  const registry = createAgentRuntimeComponentRegistry<
    AgentModelAdapter,
    AgentModelCapability
  >()

  const register = (registration: AgentModelAdapterRegistration) => {
    if (registration.manifest.kind !== 'model')
      throw new Error(`Model adapter ${registration.manifest.componentId} must use kind=model.`)
    registry.register(registration)
  }

  initial.forEach(register)

  return {
    register,
    get: componentId => registry.get(componentId),
    resolveRole: role => registry.resolve(agentModelRoleCapability(role)),
    list: () => registry.list(),
  }
}

export function agentModelRoleCapability(role: string): AgentModelCapability {
  const normalized = role.trim()
  if (!normalized)
    throw new Error('Model role must not be empty.')
  return `model.invoke:${normalized}`
}

export const REFLECTOR_ROLE_FALLBACK_ORDER = ['reflector', 'curator', 'planner', 'strategist'] as const

/**
 * Resolves the highest-priority model adapter for meta-reflection (`reflector`),
 * falling back through `curator -> planner -> strategist` when no dedicated
 * reflector model was registered.
 */
export function resolveReflectorModelAdapter(
  registry: AgentModelAdapterRegistry,
): { roleResolved: string, registration: AgentModelAdapterRegistration } | undefined {
  for (const role of REFLECTOR_ROLE_FALLBACK_ORDER) {
    const matches = registry.resolveRole(role)
    if (matches.length > 0)
      return { roleResolved: role, registration: matches[0]! }
  }
  return undefined
}

export function agentModelAdapterRegistration(params: {
  componentId: string
  roles: readonly string[]
  implementation: AgentModelAdapter
  priority?: number
  preconditions?: readonly string[]
  interruptEvents?: readonly string[]
}): AgentRuntimeComponentRegistration<AgentModelAdapter, AgentModelCapability> {
  return {
    manifest: {
      componentId: params.componentId,
      kind: 'model',
      capabilities: params.roles.map(agentModelRoleCapability),
      inputSchemaVersion: 'agent-model-invocation/v1',
      outputSchemaVersion: 'agent-model-invocation-result/v1',
      ...(params.priority === undefined ? {} : { priority: params.priority }),
      sideEffects: ['external_model_request'],
      preconditions: params.preconditions ?? [],
      interruptEvents: params.interruptEvents ?? ['timeout', 'abort', 'provider_unavailable'],
    },
    implementation: params.implementation,
  }
}
