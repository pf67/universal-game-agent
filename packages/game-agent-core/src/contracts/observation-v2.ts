import type { AtomicSurfaceCapabilities } from './surface'

import * as v from 'valibot'

export type ObservationLayerName
  = | 'frame'
    | 'text'
    | 'elements'
    | 'semantic'
    | 'focus'
    | 'sceneKey'

export interface PerceptionProviderTrace {
  providerId: string
  executed: boolean
  cacheHit?: boolean
  latencyMs: number
  producedLayers: ObservationLayerName[]
}

export interface ObservationFocusInfo {
  entityRef?: string
  label: string
  index?: number
  total?: number
  options?: string[]
  description: string
}

export interface ObservationOcrTextBlock {
  blockId: string
  text: string
  zone?: string
  bbox?: [number, number, number, number]
  confidence?: number
  isNew: boolean
}

export interface ZoneTruncationSummary {
  zone: string
  shownCount: number
  totalCount: number
  hiddenCount: number
}

export type SemanticProbeValue = string | number | boolean

export interface ObservationLayerV2 {
  sceneKey?: string
  narrativeDelta?: string
  textSource?: 'dom' | 'ocr' | 'none'
  ocrBlocks?: ObservationOcrTextBlock[]
  focus?: ObservationFocusInfo
  semantic?: Record<string, SemanticProbeValue>
  entityAddedIds?: string[]
  entityChangedIds?: string[]
  entityRemovedIds?: string[]
  perceptionTrace?: PerceptionProviderTrace[]
}

export const ObservationFocusInfoSchema = v.object({
  entityRef: v.optional(v.string()),
  label: v.string(),
  index: v.optional(v.number()),
  total: v.optional(v.number()),
  options: v.optional(v.array(v.string())),
  description: v.string(),
})

/**
 * Guardrail 3: Returns true ONLY when the active surface driver supports pointer/ref
 * clicking (`pointer`, `pointer_xy`, or `dom_ref`). Pure `gamepad` or `text`-only
 * drivers return `false`, ensuring `element-synthesis` never emits clickable `e\d+`
 * pseudo-elements on gamepad-only emulators such as GBA.
 */
export function driverSupportsPointerInput(
  capabilities: AtomicSurfaceCapabilities | undefined,
  surfaceMode?: 'dom' | 'pixel' | 'mixed',
): boolean {
  if (capabilities?.inputModes && capabilities.inputModes.length > 0) {
    return capabilities.inputModes.some(
      mode => mode === 'pointer' || mode === 'pointer_xy' || mode === 'dom_ref',
    )
  }
  return surfaceMode !== 'pixel'
}
