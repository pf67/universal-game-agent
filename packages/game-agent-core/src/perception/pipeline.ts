import type {
  ObservationLayerName,
  PerceptionProviderTrace,
} from '../contracts/observation-v2'
import type {
  AtomicSurfaceCapabilities,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicVisibleTextLine,
} from '../contracts/surface'
import type { RuntimeTuning } from '../contracts/tuning'

import { isPromptModeV32OrNewer } from '../contracts/tuning'
import { buildProjectedHudSemanticPatch } from '../logistics/hud-resource-projector'
import { cursorFocusProvider } from './providers/cursor-focus'
import { domAffordanceProvider } from './providers/dom-affordance'
import { elementSynthesisProvider } from './providers/element-synthesis'
import { textLayerProvider } from './providers/text-layer'
import { computeUnifiedSceneKey } from './scene-key'

export interface PerceptionSessionCache {
  ocrBySurfaceKey: Map<string, AtomicVisibleTextLine[]>
  lastOcrLines?: AtomicVisibleTextLine[]
  lastOcrTextKeys: Set<string>
  activeBadgesByEntityId: Map<string, string[]>
}

export function createPerceptionSessionCache(): PerceptionSessionCache {
  return {
    ocrBySurfaceKey: new Map(),
    lastOcrTextKeys: new Set(),
    activeBadgesByEntityId: new Map(),
  }
}

export interface PerceptionProviderContext {
  observation: AtomicSurfaceObservation
  previousObservation?: AtomicSurfaceObservation
  capabilities?: AtomicSurfaceCapabilities
  driver: AtomicSurfaceDriver
  tuning: RuntimeTuning
  cache: PerceptionSessionCache
  placeId?: string
}

export interface PerceptionProvider {
  providerId: string
  produces: readonly ObservationLayerName[]
  when: (ctx: PerceptionProviderContext) => boolean
  run: (ctx: PerceptionProviderContext) => Promise<{
    patch?: Partial<AtomicSurfaceObservation>
    cacheHit?: boolean
  }>
}

export const DEFAULT_PERCEPTION_PROVIDERS: readonly PerceptionProvider[] = [
  domAffordanceProvider,
  textLayerProvider,
  elementSynthesisProvider,
  cursorFocusProvider,
]

/**
 * Runs the pluggable `M3-1` perception pipeline sequentially so downstream providers
 * (such as `element-synthesis` and `cursor-focus`) consume layers enriched by upstream
 * providers (`text-layer`), and stamps per-provider latency & cache telemetry onto `layerV2`.
 */
export async function runPerceptionPipeline(params: {
  observation: AtomicSurfaceObservation
  previousObservation?: AtomicSurfaceObservation
  driver: AtomicSurfaceDriver
  tuning: RuntimeTuning
  cache: PerceptionSessionCache
  placeId?: string
  providers?: readonly PerceptionProvider[]
}): Promise<{
  observation: AtomicSurfaceObservation
  trace: PerceptionProviderTrace[]
}> {
  const providers = params.providers ?? DEFAULT_PERCEPTION_PROVIDERS
  const capabilities = params.driver.capabilities
  let current: AtomicSurfaceObservation = {
    ...params.observation,
    layerV2: {
      ...params.observation.layerV2,
    },
  }
  const trace: PerceptionProviderTrace[] = []

  for (const provider of providers) {
    const ctx: PerceptionProviderContext = {
      observation: current,
      previousObservation: params.previousObservation,
      capabilities,
      driver: params.driver,
      tuning: params.tuning,
      cache: params.cache,
      placeId: params.placeId,
    }
    if (!provider.when(ctx)) {
      trace.push({
        providerId: provider.providerId,
        executed: false,
        latencyMs: 0,
        producedLayers: [],
      })
      continue
    }

    const started = Date.now()
    const res = await provider.run(ctx)
    const latencyMs = Date.now() - started
    if (res.patch) {
      current = {
        ...current,
        ...res.patch,
        layerV2: {
          ...current.layerV2,
          ...res.patch.layerV2,
        },
      }
    }
    trace.push({
      providerId: provider.providerId,
      executed: true,
      ...(res.cacheHit !== undefined ? { cacheHit: res.cacheHit } : {}),
      latencyMs,
      producedLayers: [...provider.produces],
    })
  }

  const sceneKey = computeUnifiedSceneKey({
    observation: current,
    placeId: params.placeId,
  })
  // `M14-1A`: Project generic numeric HUD resources into `layerV2.semantic` under `v3.2` ONLY
  // so `v1-sft-compat`, `v2.2`, `v3.0`, and `v3.1` observation payloads remain 100% byte-frozen!
  const hudSemanticPatch = isPromptModeV32OrNewer(params.tuning.promptMode)
    ? buildProjectedHudSemanticPatch(current, current.layerV2?.semantic)
    : undefined
  current = {
    ...current,
    layerV2: {
      ...current.layerV2,
      ...(hudSemanticPatch
        ? {
            semantic: {
              ...hudSemanticPatch,
              ...current.layerV2?.semantic,
            },
          }
        : {}),
      sceneKey,
      perceptionTrace: trace,
    },
  }

  return {
    observation: current,
    trace,
  }
}
