/**
 * Pure state, validation, reducer, and chrome.storage.local serialization for the Chrome extension.
 * Mirrors the web app's UX contract: raw draft strings, no computation while typing,
 * explicit Calculate commits values to the engine.
 */
import {
  DTYPES,
  defaultParams,
  getLayerDef,
  parseParams,
  runArchitecture,
  toDraft,
  type Architecture,
  type DType,
  type DraftValue,
  type Framework,
  readImportNotes,
  readInputConstraints,
  type LayerInstance,
  type ParamValue,
  type RunResult,
} from '@/engine'
import { referenceCnn } from '@/presets'

export const STORAGE_KEY = 'nn-dims-extension:v1'

export interface DraftLayer extends Pick<LayerInstance, 'id' | 'type' | 'inputConstraints'> {
  params: Record<string, DraftValue>
}

export interface Draft extends Pick<Architecture, 'name' | 'framework' | 'importNotes'> {
  /** Input shape, batch included, stored as raw strings so empty/partial edits are allowed. */
  input: string[]
  layers: DraftLayer[]
}

export interface ErrorMap {
  input: Record<number, string>
  layers: Record<string, Record<string, string>>
}

export interface FieldError {
  message: string
  fieldId: string
}

export interface Committed {
  key: string
  arch: Architecture
  result: RunResult
}

export interface SavedModel {
  id: string
  name: string
  updatedAt: number
  draft: Draft
  dtype: DType
}

export interface PersistedState {
  v: 1
  activeModelId: string | null
  draft: Draft
  origin: Draft
  dtype: DType
  savedModels: SavedModel[]
}

export interface ExtensionState {
  hydrated: boolean
  activeModelId: string | null
  draft: Draft
  origin: Draft
  dtype: DType
  committed: Committed | null
  errors: ErrorMap
  savedModels: SavedModel[]
  attempt: number
}

export const emptyErrors = (): ErrorMap => ({ input: {}, layers: Object.create(null) })

export const newId = (prefix = 'l') => prefix + Math.random().toString(36).slice(2, 9)

export function draftParamsFor(
  type: string,
  given?: Record<string, ParamValue | DraftValue>,
): Record<string, DraftValue> {
  const def = getLayerDef(type)
  const out: Record<string, DraftValue> = {}
  if (!def) {
    for (const [k, v] of Object.entries(given ?? {})) {
      out[k] = typeof v === 'string' || typeof v === 'boolean' ? v : toDraft(v)
    }
    return out
  }
  const base = defaultParams(def)
  for (const p of def.params) {
    const v = given && p.key in given ? given[p.key] : base[p.key]
    out[p.key] = typeof v === 'string' || typeof v === 'boolean' ? v : toDraft(v as ParamValue)
  }
  return out
}

export function draftFromLayers(layers: LayerInstance[]): DraftLayer[] {
  const seen = new Set<string>()
  return layers.map((l) => {
    let id = l.id
    if (!id || seen.has(id)) id = newId()
    seen.add(id)
    return { ...l, id, params: draftParamsFor(l.type, l.params) }
  })
}

export function draftFromArchitecture(a: Architecture): Draft {
  return {
    name: a.name,
    framework: a.framework,
    importNotes: a.importNotes,
    input: a.input.map(String),
    layers: draftFromLayers(a.layers),
  }
}

export function cloneDraft(d: Draft): Draft {
  return {
    name: d.name,
    framework: d.framework,
    importNotes: d.importNotes?.slice(),
    input: d.input.slice(),
    layers: d.layers.map((l) => ({ ...l, params: { ...l.params } })),
  }
}

export const draftKey = (d: Draft): string => JSON.stringify([d.framework, d.input, d.layers])

export const DIM_NAMES: Record<string, string> = {
  N: 'batch size',
  C: 'channels',
  D: 'depth',
  H: 'height',
  W: 'width',
  L: 'sequence length',
  F: 'features',
}

export function inputLabels(n: number, firstLayerType?: string): string[] {
  const def = firstLayerType ? getLayerDef(firstLayerType) : undefined
  const sequence = def?.category === 'recurrent' || def?.category === 'transformer'
  const base: Record<number, string[]> = {
    1: ['N'],
    2: def?.type === 'Embedding' ? ['N', 'L'] : ['N', 'F'],
    3: sequence ? ['N', 'L', 'F'] : ['N', 'C', 'L'],
    4: ['N', 'C', 'H', 'W'],
    5: ['N', 'C', 'D', 'H', 'W'],
  }
  return base[n] ?? Array.from({ length: n }, (_, i) => (i === 0 ? 'N' : `d${i}`))
}

export function listErrors(d: Draft, errors: ErrorMap): FieldError[] {
  return [
    ...d.input.flatMap((_, i) =>
      errors.input[i] ? [{ message: errors.input[i], fieldId: `input-dim-${i}` }] : [],
    ),
    ...d.layers.flatMap((l, i) =>
      Object.entries(errors.layers[l.id] ?? {}).map(([key, m]) => ({
        message: `Layer ${i + 1} (${l.type}) · ${m}`,
        fieldId: `param-${l.id}-${key}`,
      })),
    ),
  ]
}

export function buildArchitecture(d: Draft): { arch: Architecture | null; errors: ErrorMap } {
  const errors = emptyErrors()
  const input: number[] = []
  const names = inputLabels(d.input.length, d.layers[0]?.type)
  d.input.forEach((raw, i) => {
    const s = raw.trim()
    const v = Number(s)
    if (s === '' || !Number.isInteger(v) || v < 1) {
      errors.input[i] = `Input ${names[i]}${s === '' ? ' is empty:' : `: “${s}” is not valid,`} enter a whole number ≥ 1`
    } else {
      input.push(v)
    }
  })
  const layers: LayerInstance[] = []
  d.layers.forEach((l) => {
    const def = getLayerDef(l.type)
    if (!def) {
      layers.push({ id: l.id, type: l.type, params: {} })
      return
    }
    const r = parseParams(def, l.params)
    if (Object.keys(r.errors).length) errors.layers[l.id] = r.errors
    layers.push({ ...l, params: r.params })
  })
  if (listErrors(d, errors).length) return { arch: null, errors }
  return { arch: { version: 1, name: d.name, framework: d.framework, importNotes: d.importNotes, input, layers }, errors }
}

function calculate(s: ExtensionState): ExtensionState {
  const { arch, errors } = buildArchitecture(s.draft)
  if (!arch) return { ...s, errors }
  const result = runArchitecture(arch)
  return {
    ...s,
    errors: emptyErrors(),
    committed: { key: draftKey(s.draft), arch, result },
  }
}

export function createInitialState(): ExtensionState {
  const draft = draftFromArchitecture(referenceCnn)
  return calculate({
    hydrated: false,
    activeModelId: null,
    draft,
    origin: cloneDraft(draft),
    dtype: 'fp32',
    committed: null,
    errors: emptyErrors(),
    savedModels: [],
    attempt: 0,
  })
}

export type ExtensionAction =
  | { type: 'hydrate'; persisted: PersistedState | null }
  | { type: 'calculate' }
  | { type: 'setInput'; index: number; value: string }
  | { type: 'addDim' }
  | { type: 'removeDim'; index: number }
  | { type: 'setParam'; id: string; key: string; value: DraftValue }
  | { type: 'setFramework'; framework: Framework }
  | { type: 'setDtype'; dtype: DType }
  | { type: 'addLayer'; layerType: string; id?: string }
  | { type: 'removeLayer'; id: string }
  | { type: 'moveLayer'; id: string; dir: -1 | 1 }
  | { type: 'changeType'; id: string; layerType: string }
  | { type: 'load'; draft: Draft; calculate?: boolean }
  | { type: 'reset' }
  | { type: 'clearLayers' }
  | { type: 'saveModel'; name: string; asNew?: boolean; id?: string; now?: number }
  | { type: 'switchModel'; id: string }
  | { type: 'deleteModel'; id: string }

function withoutError(errors: ErrorMap, id: string, key: string): ErrorMap {
  if (!errors.layers[id]?.[key]) return errors
  const { [key]: _drop, ...rest } = errors.layers[id]
  return { ...errors, layers: { ...errors.layers, [id]: rest } }
}

export function reducer(s: ExtensionState, a: ExtensionAction): ExtensionState {
  const setDraft = (draft: Draft, errors = s.errors): ExtensionState => ({ ...s, draft, errors })
  const d = s.draft

  switch (a.type) {
    case 'hydrate': {
      if (!a.persisted) return { ...s, hydrated: true }
      const next: ExtensionState = {
        ...s,
        hydrated: true,
        activeModelId: a.persisted.activeModelId,
        draft: cloneDraft(a.persisted.draft),
        origin: cloneDraft(a.persisted.origin),
        dtype: a.persisted.dtype,
        savedModels: a.persisted.savedModels.map((m) => ({ ...m, draft: cloneDraft(m.draft) })),
        committed: null,
        errors: emptyErrors(),
      }
      return calculate(next)
    }
    case 'calculate':
      return calculate({ ...s, attempt: s.attempt + 1 })
    case 'setInput': {
      const input = d.input.slice()
      input[a.index] = a.value
      const { [a.index]: _x, ...restIn } = s.errors.input
      return setDraft({ ...d, input }, { ...s.errors, input: restIn })
    }
    case 'addDim':
      return setDraft({ ...d, input: [...d.input, '1'] })
    case 'removeDim':
      return setDraft({ ...d, input: d.input.filter((_, i) => i !== a.index) }, { ...s.errors, input: {} })
    case 'setParam':
      return setDraft(
        {
          ...d,
          layers: d.layers.map((l) => (l.id === a.id ? { ...l, params: { ...l.params, [a.key]: a.value } } : l)),
        },
        withoutError(s.errors, a.id, a.key),
      )
    case 'setFramework':
      return setDraft({ ...d, framework: a.framework })
    case 'setDtype':
      return { ...s, dtype: a.dtype }
    case 'addLayer':
      return setDraft({
        ...d,
        layers: [...d.layers, { id: a.id ?? newId(), type: a.layerType, inputConstraints: undefined, params: draftParamsFor(a.layerType) }],
      })
    case 'removeLayer':
      return setDraft({ ...d, layers: d.layers.filter((l) => l.id !== a.id) })
    case 'moveLayer': {
      const i = d.layers.findIndex((l) => l.id === a.id)
      const j = i + a.dir
      if (i < 0 || j < 0 || j >= d.layers.length) return s
      const layers = d.layers.slice()
      ;[layers[i], layers[j]] = [layers[j], layers[i]]
      return setDraft({ ...d, layers })
    }
    case 'changeType':
      return setDraft(
        {
          ...d,
          layers: d.layers.map((l) =>
            l.id === a.id ? { ...l, type: a.layerType, inputConstraints: undefined, params: draftParamsFor(a.layerType) } : l,
          ),
        },
        { ...s.errors, layers: { ...s.errors.layers, [a.id]: {} } },
      )
    case 'load': {
      const next: ExtensionState = {
        ...s,
        activeModelId: null,
        draft: cloneDraft(a.draft),
        origin: cloneDraft(a.draft),
        errors: emptyErrors(),
      }
      return a.calculate ? calculate(next) : next
    }
    case 'reset':
      return calculate({ ...s, draft: cloneDraft(s.origin), errors: emptyErrors() })
    case 'clearLayers':
      return calculate({ ...s, draft: { ...d, layers: [], importNotes: undefined }, errors: emptyErrors() })
    case 'saveModel': {
      const trimmed = a.name.trim()
      if (!trimmed) return s
      const updatedAt = a.now ?? Date.now()
      const existing = !a.asNew && s.activeModelId ? s.savedModels.find((m) => m.id === s.activeModelId) : undefined
      const id = existing ? existing.id : (a.id ?? newId('m'))
      const savedDraft: Draft = { ...cloneDraft(d), name: trimmed }
      const entry: SavedModel = {
        id,
        name: trimmed,
        updatedAt,
        draft: savedDraft,
        dtype: s.dtype,
      }
      const savedModels = existing
        ? s.savedModels.map((m) => (m.id === id ? entry : m))
        : [entry, ...s.savedModels]
      return {
        ...s,
        activeModelId: id,
        draft: savedDraft,
        origin: cloneDraft(savedDraft),
        savedModels,
      }
    }
    case 'switchModel': {
      const target = s.savedModels.find((m) => m.id === a.id)
      if (!target) return s
      return calculate({
        ...s,
        activeModelId: target.id,
        draft: cloneDraft(target.draft),
        origin: cloneDraft(target.draft),
        dtype: target.dtype,
        errors: emptyErrors(),
      })
    }
    case 'deleteModel': {
      const savedModels = s.savedModels.filter((m) => m.id !== a.id)
      return {
        ...s,
        activeModelId: s.activeModelId === a.id ? null : s.activeModelId,
        savedModels,
      }
    }
  }
}

/* ---------- Serialization for chrome.storage.local ---------- */

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function isDType(v: unknown): v is DType {
  return typeof v === 'string' && (DTYPES as readonly string[]).includes(v)
}

function normalizeDraft(raw: unknown): Draft | null {
  if (!isRecord(raw)) return null
  if (raw.framework !== 'pytorch' && raw.framework !== 'keras') return null
  if (!Array.isArray(raw.input) || raw.input.length === 0) return null
  if (!Array.isArray(raw.layers)) return null
  const layers: DraftLayer[] = []
  const seen = new Set<string>()
  for (const item of raw.layers) {
    if (!isRecord(item) || typeof item.type !== 'string') return null
    let id = typeof item.id === 'string' && item.id ? item.id : newId()
    if (seen.has(id)) id = newId()
    seen.add(id)
    const params: Record<string, DraftValue> = {}
    if (isRecord(item.params)) {
      for (const [k, v] of Object.entries(item.params)) {
        if (typeof v === 'string' || typeof v === 'boolean') params[k] = v
        else if (typeof v === 'number') params[k] = String(v)
        else if (Array.isArray(v)) params[k] = v.map(String).join(', ')
      }
    }
    const inputConstraints = readInputConstraints(item.inputConstraints)
    layers.push({ id, type: item.type, params, ...(inputConstraints ? { inputConstraints } : {}) })
  }
  return {
    name: typeof raw.name === 'string' ? raw.name : undefined,
    framework: raw.framework,
    importNotes: readImportNotes(raw.importNotes),
    input: raw.input.map(String),
    layers,
  }
}

function normalizeSavedModel(raw: unknown): SavedModel | null {
  if (!isRecord(raw)) return null
  if (typeof raw.id !== 'string' || !raw.id) return null
  if (typeof raw.name !== 'string' || !raw.name.trim()) return null
  const draft = normalizeDraft(raw.draft)
  if (!draft) return null
  return {
    id: raw.id,
    name: raw.name.trim(),
    updatedAt: typeof raw.updatedAt === 'number' && Number.isFinite(raw.updatedAt) ? raw.updatedAt : 0,
    draft,
    dtype: isDType(raw.dtype) ? raw.dtype : 'fp32',
  }
}

export function serializeState(s: ExtensionState): PersistedState {
  return {
    v: 1,
    activeModelId: s.activeModelId,
    draft: cloneDraft(s.draft),
    origin: cloneDraft(s.origin),
    dtype: s.dtype,
    savedModels: s.savedModels.map((m) => ({
      id: m.id,
      name: m.name,
      updatedAt: m.updatedAt,
      draft: cloneDraft(m.draft),
      dtype: m.dtype,
    })),
  }
}

export function deserializeState(raw: unknown): PersistedState | null {
  if (!isRecord(raw) || raw.v !== 1) return null
  const draft = normalizeDraft(raw.draft)
  if (!draft) return null
  const origin = normalizeDraft(raw.origin) ?? cloneDraft(draft)
  const dtype: DType = isDType(raw.dtype) ? raw.dtype : 'fp32'
  const savedModels: SavedModel[] = []
  const seenIds = new Set<string>()
  if (Array.isArray(raw.savedModels)) {
    for (const item of raw.savedModels) {
      const m = normalizeSavedModel(item)
      if (m && !seenIds.has(m.id)) {
        seenIds.add(m.id)
        savedModels.push(m)
      }
    }
  }
  const activeModelId =
    typeof raw.activeModelId === 'string' && seenIds.has(raw.activeModelId) ? raw.activeModelId : null
  return { v: 1, activeModelId, draft, origin, dtype, savedModels }
}
