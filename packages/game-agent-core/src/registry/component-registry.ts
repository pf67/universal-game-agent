export type AgentRuntimeComponentKind
  = | 'model'
    | 'sensor'
    | 'executor'
    | 'policy'
    | 'domain'

export interface AgentRuntimeComponentManifest<Capability extends string = string> {
  componentId: string
  kind: AgentRuntimeComponentKind
  capabilities: readonly Capability[]
  inputSchemaVersion: string
  outputSchemaVersion: string
  priority?: number
  sideEffects: readonly string[]
  preconditions: readonly string[]
  interruptEvents: readonly string[]
}

export interface AgentRuntimeComponentRegistration<
  Implementation,
  Capability extends string = string,
> {
  manifest: AgentRuntimeComponentManifest<Capability>
  implementation: Implementation
}

export interface AgentRuntimeComponentRegistry<
  Implementation,
  Capability extends string = string,
> {
  register: (registration: AgentRuntimeComponentRegistration<Implementation, Capability>) => void
  get: (componentId: string) => AgentRuntimeComponentRegistration<Implementation, Capability> | undefined
  resolve: (capability: Capability) => AgentRuntimeComponentRegistration<Implementation, Capability>[]
  list: () => AgentRuntimeComponentRegistration<Implementation, Capability>[]
}

/**
 * Creates a composition-root registry without importing any concrete model,
 * tool, domain, or orchestration policy.
 *
 * Registration is mutable only during composition. Reads return cloned
 * manifests so runtime consumers cannot rewrite another plugin's declaration.
 */
export function createAgentRuntimeComponentRegistry<
  Implementation,
  Capability extends string = string,
>(
  initial: readonly AgentRuntimeComponentRegistration<Implementation, Capability>[] = [],
): AgentRuntimeComponentRegistry<Implementation, Capability> {
  const registrations = new Map<string, AgentRuntimeComponentRegistration<Implementation, Capability>>()

  const register = (
    registration: AgentRuntimeComponentRegistration<Implementation, Capability>,
  ) => {
    const normalized = normalizeRegistration(registration)
    if (registrations.has(normalized.manifest.componentId))
      throw new Error(`Runtime component ${normalized.manifest.componentId} is already registered.`)
    registrations.set(normalized.manifest.componentId, normalized)
  }

  for (const registration of initial)
    register(registration)

  return {
    register,
    get(componentId) {
      const registration = registrations.get(componentId)
      return registration ? cloneRegistration(registration) : undefined
    },
    resolve(capability) {
      return [...registrations.values()]
        .filter(registration => registration.manifest.capabilities.includes(capability))
        .sort(compareRegistrations)
        .map(cloneRegistration)
    },
    list() {
      return [...registrations.values()]
        .sort(compareRegistrations)
        .map(cloneRegistration)
    },
  }
}

function normalizeRegistration<
  Implementation,
  Capability extends string,
>(
  registration: AgentRuntimeComponentRegistration<Implementation, Capability>,
): AgentRuntimeComponentRegistration<Implementation, Capability> {
  const componentId = registration.manifest.componentId.trim()
  if (!componentId)
    throw new Error('Runtime componentId must not be empty.')
  const capabilities = uniqueNonEmpty(registration.manifest.capabilities)
  if (capabilities.length === 0)
    throw new Error(`Runtime component ${componentId} must declare at least one capability.`)
  if (!registration.manifest.inputSchemaVersion.trim() || !registration.manifest.outputSchemaVersion.trim())
    throw new Error(`Runtime component ${componentId} must declare input and output schema versions.`)

  return {
    manifest: {
      ...registration.manifest,
      componentId,
      capabilities,
      inputSchemaVersion: registration.manifest.inputSchemaVersion.trim(),
      outputSchemaVersion: registration.manifest.outputSchemaVersion.trim(),
      sideEffects: uniqueNonEmpty(registration.manifest.sideEffects),
      preconditions: uniqueNonEmpty(registration.manifest.preconditions),
      interruptEvents: uniqueNonEmpty(registration.manifest.interruptEvents),
    },
    implementation: registration.implementation,
  }
}

function cloneRegistration<
  Implementation,
  Capability extends string,
>(
  registration: AgentRuntimeComponentRegistration<Implementation, Capability>,
): AgentRuntimeComponentRegistration<Implementation, Capability> {
  return {
    manifest: {
      ...registration.manifest,
      capabilities: [...registration.manifest.capabilities],
      sideEffects: [...registration.manifest.sideEffects],
      preconditions: [...registration.manifest.preconditions],
      interruptEvents: [...registration.manifest.interruptEvents],
    },
    implementation: registration.implementation,
  }
}

function compareRegistrations<
  Implementation,
  Capability extends string,
>(
  left: AgentRuntimeComponentRegistration<Implementation, Capability>,
  right: AgentRuntimeComponentRegistration<Implementation, Capability>,
) {
  return (right.manifest.priority ?? 0) - (left.manifest.priority ?? 0)
    || left.manifest.componentId.localeCompare(right.manifest.componentId)
}

function uniqueNonEmpty<Value extends string>(values: readonly Value[]) {
  return [...new Set(values.map(value => value.trim()).filter(Boolean))] as Value[]
}
