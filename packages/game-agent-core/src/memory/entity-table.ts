export type EntityPrimitiveValue = string | number | boolean

export type EntityKind = 'item' | 'character' | 'location' | 'door' | 'flag' | 'resource' | 'generic'

export type EntityAttributeOrigin = 'world_observed' | 'model_inferred'

export interface EntityAttributeObservationMeta {
  origin: EntityAttributeOrigin
  observedAtStep: number
  observedPhase?: 'before' | 'after'
  observedSceneKey?: string
  sceneScoped?: boolean
}

export interface EntityRecord {
  entityKey: string
  kind: EntityKind
  label: string
  attrs: Record<string, EntityPrimitiveValue>
  /**
   * Authoritative attributes populated strictly from independent world observations,
   * resource channels, or verified environment sensors (`M13-1-R4 P0-01.1`) —
   * NEVER mutated by model `memory.write` / `stepMemoryNotes` or Curator LLM patches!
   */
  worldObservedAttrs?: Record<string, EntityPrimitiveValue>
  worldObservedMeta?: Record<string, EntityAttributeObservationMeta>
  attributeMeta?: Record<string, EntityAttributeObservationMeta>
  inferredAttrs?: Record<string, EntityPrimitiveValue>
  sceneKey?: string
  updatedAtStep: number
}

export interface GenericEntityTableState {
  entities: Record<string, EntityRecord>
}

export function createGenericEntityTable(): GenericEntityTableState {
  return {
    entities: {},
  }
}

function inferEntityKind(key: string, scope?: string): EntityKind {
  const s = `${scope ?? ''}:${key}`.toLowerCase()
  if (s.includes('item') || s.includes('inv') || s.includes('loot'))
    return 'item'
  if (s.includes('door') || s.includes('gate') || s.includes('lock') || s.includes('exit'))
    return 'door'
  if (s.includes('flag') || s.includes('branch') || s.includes('choice'))
    return 'flag'
  if (s.includes('char') || s.includes('npc') || s.includes('unit'))
    return 'character'
  if (s.includes('room') || s.includes('loc') || s.includes('region') || s.includes('place'))
    return 'location'
  if (s.includes('res') || s.includes('score') || s.includes('hp') || s.includes('cost'))
    return 'resource'
  return 'generic'
}

function computeDeterministicSlugHash16(raw: string): string {
  // Dual independent 32-bit FNV-1a hashes (64-bit hex) to disambiguate slugs > 96 chars without module cycles
  let h1 = 0x811C9DC5
  let h2 = 0x9E3779B9
  for (let i = 0; i < raw.length; i += 1) {
    const code = raw.charCodeAt(i)
    h1 ^= code
    h1 = Math.imul(h1, 0x01000193)
    h2 ^= (code + ((i & 0xFF) << 8))
    h2 = Math.imul(h2, 0x85EBCA6B)
  }
  return `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`
}

/**
 * Shared canonical Unicode entity slug (`M13-1-R8 P1-07`):
 * - NFC-normalized and case-folded;
 * - Preserves combining marks (`\p{M}`) alongside letters (`\p{L}`) and digits (`\p{N}`), so
 *   Devanagari/accented distinctions like `'क'` vs `'का'` never collapse;
 * - Avoids 48-char prefix truncation collisions by preserving up to 96 UTF-16 code units verbatim
 *   and appending a deterministic 16-hex hash suffix beyond 96 units.
 */
export function normalizeCanonicalUnicodeEntitySlug(raw: string): string {
  const normalized = raw.normalize('NFC').trim().toLowerCase()
  const tokens = normalized.match(/[\p{L}\p{M}\p{N}]+/gu)
  const joined = tokens ? tokens.join('_') : ''
  if (joined.length <= 96)
    return joined
  return `${joined.slice(0, 79)}_${computeDeterministicSlugHash16(joined)}`
}

export function normalizeCanonicalEntityAttrKey(rawAttr: string): string {
  return rawAttr.normalize('NFC').trim().toLowerCase()
}

export function normalizeEntityKey(rawKey: string): string {
  return normalizeCanonicalUnicodeEntitySlug(rawKey) || 'entity'
}

function normalizeAttrBagKeys(
  bag: Record<string, EntityPrimitiveValue> | undefined,
): Record<string, EntityPrimitiveValue> | undefined {
  if (!bag)
    return undefined
  const out: Record<string, EntityPrimitiveValue> = {}
  for (const [k, v] of Object.entries(bag)) {
    const canon = normalizeCanonicalEntityAttrKey(k)
    if (canon)
      out[canon] = v
  }
  return out
}

function normalizeMetaBagKeys(
  bag: Record<string, EntityAttributeObservationMeta> | undefined,
): Record<string, EntityAttributeObservationMeta> {
  const out: Record<string, EntityAttributeObservationMeta> = {}
  if (!bag)
    return out
  for (const [k, v] of Object.entries(bag)) {
    const canon = normalizeCanonicalEntityAttrKey(k)
    if (canon)
      out[canon] = v
  }
  return out
}

export function upsertEntityRecord(
  table: GenericEntityTableState,
  input: {
    entityKey: string
    kind?: EntityKind
    label?: string
    attrs?: Record<string, EntityPrimitiveValue>
    attributeOrigin?: EntityAttributeOrigin
    observedPhase?: 'before' | 'after'
    sceneScoped?: boolean
    sceneKey?: string
    stepIndex: number
  },
): GenericEntityTableState {
  const key = normalizeEntityKey(input.entityKey)
  const prev = table.entities[key]
  const origin: EntityAttributeOrigin = input.attributeOrigin ?? 'world_observed'
  const normalizedIncomingAttrs = normalizeAttrBagKeys(input.attrs)
  const prevCombined = normalizeAttrBagKeys(prev?.attrs)
  const prevWorld = normalizeAttrBagKeys(
    prev?.worldObservedAttrs ?? (prev && prev.inferredAttrs === undefined ? prev.attrs : undefined),
  )
  const prevInferred = normalizeAttrBagKeys(prev?.inferredAttrs)

  // `M13-1-R8 P1-10A`: Values and metadata share ONE canonical NFC-lowercase attribute key atomically,
  // preventing mixed-case duplicates (`safeAnchor: true` + `safeanchor: false`) from ever desyncing!
  const nextWorld = origin === 'world_observed'
    ? {
        ...prevWorld,
        ...normalizedIncomingAttrs,
      }
    : (prevWorld ? { ...prevWorld } : undefined)
  const nextInferred = origin === 'model_inferred'
    ? {
        ...prevInferred,
        ...normalizedIncomingAttrs,
      }
    : (prevInferred ? { ...prevInferred } : undefined)
  const nextAttrMeta: Record<string, EntityAttributeObservationMeta> = normalizeMetaBagKeys(prev?.attributeMeta)
  const nextWorldMeta: Record<string, EntityAttributeObservationMeta> = normalizeMetaBagKeys(prev?.worldObservedMeta)
  if (normalizedIncomingAttrs) {
    for (const normAttr of Object.keys(normalizedIncomingAttrs)) {
      const metaEntry: EntityAttributeObservationMeta = {
        origin,
        observedAtStep: input.stepIndex,
        ...(input.observedPhase ? { observedPhase: input.observedPhase } : {}),
        ...(input.sceneKey ? { observedSceneKey: input.sceneKey } : {}),
        ...(input.sceneScoped !== undefined ? { sceneScoped: input.sceneScoped } : {}),
      }
      nextAttrMeta[normAttr] = metaEntry
      if (origin === 'world_observed')
        nextWorldMeta[normAttr] = metaEntry
    }
  }
  const nextRecord: EntityRecord = {
    entityKey: key,
    kind: input.kind ?? prev?.kind ?? inferEntityKind(key),
    label: input.label?.trim() || prev?.label || input.entityKey.trim() || key,
    attrs: {
      ...prevCombined,
      ...normalizedIncomingAttrs,
    },
    ...(nextWorld ? { worldObservedAttrs: nextWorld } : {}),
    ...(Object.keys(nextWorldMeta).length > 0 ? { worldObservedMeta: nextWorldMeta } : {}),
    ...(Object.keys(nextAttrMeta).length > 0 ? { attributeMeta: nextAttrMeta } : {}),
    ...(nextInferred ? { inferredAttrs: nextInferred } : {}),
    sceneKey: input.sceneKey ?? prev?.sceneKey,
    updatedAtStep: input.stepIndex,
  }
  return {
    entities: {
      ...table.entities,
      [key]: nextRecord,
    },
  }
}

/**
 * Projects structured `memoryNotes` / `memory.write` entries (`scope` in
 * `inventory | item | entity | door | flag | resource`, or prefixed key `item:* | door:* | flag:* | inv:*`)
 * into `GenericEntityTableState` so `SemanticPredicate` (`entity_attr_equals`) and
 * cross-scene working memory can query entity state deterministically.
 */
export function ingestMemoryNoteIntoEntityTable(
  table: GenericEntityTableState,
  note: {
    key: string
    scope: string
    fact: string
    sceneKey?: string
  },
  stepIndex: number,
): GenericEntityTableState {
  const lowerScope = note.scope.trim().toLowerCase()
  const lowerKey = note.key.trim().toLowerCase()
  const isEntityScoped = ['inventory', 'item', 'entity', 'door', 'flag', 'resource'].includes(lowerScope)
    || /^(?:item|inv|entity|door|flag|res)[:_-]/i.test(lowerKey)
  if (!isEntityScoped)
    return table

  const cleanRawKey = note.key.replace(/^(?:item|inv|entity|door|flag|res)[:_-]/i, '').trim() || note.key
  const attrs: Record<string, EntityPrimitiveValue> = {
    status: note.fact.trim().slice(0, 120),
  }

  // Parse explicit `k=v` pairs inside `fact` when present (e.g. `held=true, unlocked=true, count=2`)
  const kvMatches = note.fact.matchAll(/\b([a-z_]\w{0,23})\s*=\s*(true|false|-?\d+(?:\.\d+)?|[\w-]{1,24})\b/gi)
  for (const m of kvMatches) {
    const attrKey = m[1]!.toLowerCase()
    const rawVal = m[2]!
    if (rawVal.toLowerCase() === 'true')
      attrs[attrKey] = true
    else if (rawVal.toLowerCase() === 'false')
      attrs[attrKey] = false
    else if (/^-?\d+(?:\.\d+)?$/.test(rawVal))
      attrs[attrKey] = Number(rawVal)
    else
      attrs[attrKey] = rawVal
  }

  if (lowerScope === 'inventory' || lowerKey.startsWith('inv:') || lowerKey.startsWith('inv_')) {
    if (attrs.held === undefined)
      attrs.held = true
  }

  return upsertEntityRecord(table, {
    entityKey: cleanRawKey,
    kind: inferEntityKind(note.key, note.scope),
    label: cleanRawKey,
    attrs,
    attributeOrigin: 'model_inferred',
    sceneKey: note.sceneKey,
    stepIndex,
  })
}

export function formatEntityTableDigest(
  table: GenericEntityTableState,
  maxItems = 8,
): string {
  const records = Object.values(table.entities)
    .sort((a, b) => b.updatedAtStep - a.updatedAtStep)
    .slice(0, maxItems)
  if (records.length === 0)
    return ''
  const parts = records.map((rec) => {
    const kv = Object.entries(rec.attrs)
      .slice(0, 3)
      .map(([k, val]) => `${k}=${String(val)}`)
      .join(', ')
    return `${rec.entityKey}[${rec.kind}]{${kv}}`
  })
  return `[Entities]: ${parts.join(' | ')}`
}
