/**
 * Draft state (raw strings typed by the user) and its reducer.
 * The engine only ever sees values produced by `buildArchitecture`, called on Calculate.
 */
import {
  getLayerDef,
  parseParams,
  runArchitecture,
  toDraft,
  defaultParams,
  type Architecture,
  type DraftValue,
  type DType,
  type Framework,
  readImportNotes,
  readInputConstraints,
  type LayerInstance,
  type LayerResult,
  type ParamValue,
  type RunResult,
} from '@/engine'
import { referenceCnn } from '@/presets'

export interface DraftLayer extends Pick<LayerInstance, 'id' | 'type' | 'inputConstraints'> {
  params: Record<string, DraftValue>
}

export interface Draft extends Pick<Architecture, 'name' | 'framework' | 'importNotes'> {
  /** Input shape, batch included, raw strings. */
  input: string[]
  layers: DraftLayer[]
}

export interface ErrorMap {
  input: Record<number, string>
  layers: Record<string, Record<string, string>>
}

/** One faulty field, ready to be listed and linked to its input element. */
export interface FieldError {
  message: string
  /** DOM id of the input. */
  fieldId: string
}

/** What Undo brings back, and what it undoes. */
export interface UndoPoint {
  draft: Draft
  label: 'clear' | 'reset' | 'delete' | 'edits'
  /** The draft right after the undone action: tells whether Undo would discard newer work. */
  after: Draft
}

/** Figures of one layer in another run (before the last change, or with the other framework). */
export type LayerFigures = Pick<LayerResult, 'output' | 'trainable' | 'nonTrainable'>

export interface Committed {
  key: string
  arch: Architecture
  result: RunResult
  /** Figures of the previous Calculate on the same network, to show the effect of a change. */
  previous?: Map<string, LayerFigures>
  /** Figures of the same network counted the other framework's way. */
  otherFramework: Map<string, LayerFigures>
}

export interface State {
  draft: Draft
  /** The architecture as last loaded (preset or import): what "Reset" restores. */
  origin: Draft
  /** Set by Reset, Clear and Delete. Not persisted. */
  undo?: UndoPoint
  dtype: DType
  committed: Committed | null
  errors: ErrorMap
  /** Incremented by every explicit Calculate, so the UI can react to it (scroll to the first error). */
  attempt: number
}

export const emptyErrors = (): ErrorMap => ({ input: {}, layers: Object.create(null) })

export const newId = () => 'l' + Math.random().toString(36).slice(2, 9)

/** Fresh draft params for a layer type, from its defaults. */
export function draftParamsFor(type: string, given?: Record<string, ParamValue | DraftValue>): Record<string, DraftValue> {
  const def = getLayerDef(type)
  const out: Record<string, DraftValue> = {}
  if (!def) {
    for (const [k, v] of Object.entries(given ?? {})) out[k] = typeof v === 'string' || typeof v === 'boolean' ? v : toDraft(v)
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
  return { name: a.name, framework: a.framework, importNotes: a.importNotes, input: a.input.map(String), layers: draftFromLayers(a.layers) }
}

const coreKey = (d: Draft) => JSON.stringify([d.framework, d.input, d.layers])
export const draftKey = coreKey

/** Parse the draft into a committed Architecture; collects every parse error. */
export function buildArchitecture(d: Draft): { arch: Architecture | null; errors: ErrorMap } {
  const errors = emptyErrors()
  const input: number[] = []
  const names = inputLabels(d.input.length, d.layers[0]?.type)
  d.input.forEach((raw, i) => {
    const s = raw.trim()
    const v = Number(s)
    if (s === '' || !Number.isInteger(v) || v < 1) {
      errors.input[i] = `Input ${names[i]}${s === '' ? ' is empty:' : `: “${s}” is not valid,`} enter a whole number ≥ 1`
    } else input.push(v)
  })
  const layers: LayerInstance[] = []
  d.layers.forEach((l) => {
    const def = getLayerDef(l.type)
    if (!def) {
      // Unknown type: let the engine report it on the row instead of blocking the whole run.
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

/** Errors in visual order. Derived from the draft, so fixed fields and deleted layers drop out at once. */
export function listErrors(d: Draft, errors: ErrorMap): FieldError[] {
  return [
    ...d.input.flatMap((_, i) => (errors.input[i] ? [{ message: errors.input[i], fieldId: `input-dim-${i}` }] : [])),
    ...d.layers.flatMap((l, i) =>
      Object.entries(errors.layers[l.id] ?? {}).map(([key, m]) => ({ message: `Layer ${i + 1} (${l.type}) · ${m}`, fieldId: `param-${l.id}-${key}` })),
    ),
  ]
}

/** Full names of the input dimension letters (shown as tooltips). */
export const DIM_NAMES: Record<string, string> = {
  N: 'batch size',
  C: 'channels',
  D: 'depth',
  H: 'height',
  W: 'width',
  L: 'sequence length',
  F: 'features',
}

/**
 * Letters for the input dimensions, from the rank and the first layer:
 * (N, L) token ids for an Embedding, (N, L, F) for recurrent/transformer inputs,
 * channels-first (N, C, …) otherwise.
 */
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

function calculate(s: State): State {
  const { arch, errors } = buildArchitecture(s.draft)
  if (!arch) return { ...s, errors } // keep last results
  const result = runArchitecture(arch)
  const other = runArchitecture({ ...arch, framework: arch.framework === 'pytorch' ? 'keras' : 'pytorch' })
  return { ...s, errors: emptyErrors(), committed: { key: coreKey(s.draft), arch, result, otherFramework: figures(other) } }
}

const figures = (r: RunResult) => new Map<string, LayerFigures>(r.layers.filter((l) => l.output).map((l) => [l.id, l]))

/** Calculate after an edit: keeps the figures of the last run, unless nothing changed since. */
function recalculate(s: State): State {
  const next = calculate({ ...s, attempt: s.attempt + 1 })
  if (!s.committed || !next.committed || next.committed === s.committed) return next
  const previous = next.committed.key === s.committed.key ? s.committed.previous : figures(s.committed.result)
  return { ...next, committed: { ...next.committed, previous } }
}

export type Action =
  | { type: 'calculate' }
  | { type: 'setInput'; index: number; value: string }
  | { type: 'addDim' }
  | { type: 'removeDim'; index: number }
  | { type: 'setParam'; id: string; key: string; value: DraftValue }
  | { type: 'setFramework'; framework: Framework }
  | { type: 'setDtype'; dtype: DType }
  | { type: 'addLayer'; layerType: string; id?: string }
  | { type: 'removeLayer'; id: string }
  | { type: 'duplicateLayer'; id: string; newId?: string }
  | { type: 'moveLayer'; id: string; dir: -1 | 1 }
  | { type: 'changeType'; id: string; layerType: string }
  | { type: 'load'; draft: Draft; calculate?: boolean }
  | { type: 'reset' }
  | { type: 'clearLayers' }
  | { type: 'undoReset' }

function withoutError(errors: ErrorMap, id: string, key: string): ErrorMap {
  if (!errors.layers[id]?.[key]) return errors
  const { [key]: _drop, ...rest } = errors.layers[id]
  return { ...errors, layers: { ...errors.layers, [id]: rest } }
}

export function reducer(s: State, a: Action): State {
  const setDraft = (draft: Draft, errors = s.errors): State => ({ ...s, draft, errors })
  const d = s.draft
  const withUndo = (label: UndoPoint['label'], next: State): State => ({ ...next, undo: { draft: d, label, after: next.draft } })
  switch (a.type) {
    case 'calculate':
      return recalculate(s)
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
        { ...d, layers: d.layers.map((l) => (l.id === a.id ? { ...l, params: { ...l.params, [a.key]: a.value } } : l)) },
        withoutError(s.errors, a.id, a.key),
      )
    case 'setFramework':
      return setDraft({ ...d, framework: a.framework })
    case 'setDtype':
      return { ...s, dtype: a.dtype }
    case 'addLayer':
      return setDraft({ ...d, layers: [...d.layers, { id: a.id ?? newId(), type: a.layerType, inputConstraints: undefined, params: draftParamsFor(a.layerType) }] })
    case 'removeLayer':
      return withUndo('delete', { ...s, draft: { ...d, layers: d.layers.filter((l) => l.id !== a.id) } })
    case 'duplicateLayer': {
      const i = d.layers.findIndex((l) => l.id === a.id)
      if (i < 0) return s
      const copy = { ...d.layers[i], id: a.newId ?? newId(), params: { ...d.layers[i].params } }
      const layers = d.layers.slice()
      layers.splice(i + 1, 0, copy)
      return setDraft({ ...d, layers })
    }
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
        { ...d, layers: d.layers.map((l) => (l.id === a.id ? { ...l, type: a.layerType, inputConstraints: undefined, params: draftParamsFor(a.layerType) } : l)) },
        { ...s.errors, layers: { ...s.errors.layers, [a.id]: {} } },
      )
    case 'load': {
      const next = { ...s, draft: a.draft, origin: a.draft, undo: undefined, errors: emptyErrors() }
      return a.calculate ? calculate(next) : next
    }
    case 'reset':
      return calculate(withUndo('reset', { ...s, draft: s.origin, errors: emptyErrors() }))
    case 'clearLayers':
      return calculate(withUndo('clear', { ...s, draft: { ...d, layers: [], importNotes: undefined }, errors: emptyErrors() }))
    case 'undoReset': {
      if (!s.undo) return s
      const back = { ...s, draft: s.undo.draft, undo: undefined, errors: emptyErrors() }
      // Work done since the undone action is kept behind a second Undo instead of being lost.
      const next = d === s.undo.after ? back : withUndo('edits', back)
      // Bringing one layer back is an edit: like any edit, it waits for Calculate.
      return s.undo.label === 'delete' ? next : calculate(next)
    }
  }
}

/* ---------- persistence ---------- */

export const STORAGE_KEY = 'nn-dims:v1'

export function initState(): State {
  let draft = draftFromArchitecture(referenceCnn)
  let origin = draft
  let dtype: DType = 'fp32'
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const p = JSON.parse(raw)
      const dr = p?.draft
      if (isDraft(dr)) draft = normalizeDraft(dr)
      if (isDraft(p?.origin)) origin = normalizeDraft(p.origin)
      else origin = draft
      if (typeof p?.dtype === 'string' && ['fp64', 'fp32', 'fp16', 'bf16', 'int8'].includes(p.dtype)) dtype = p.dtype
    }
  } catch {
    /* corrupted storage: fall back to the default preset */
  }
  return calculate({ draft, origin, dtype, committed: null, errors: emptyErrors(), attempt: 0 })
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function isDraft(dr: any): boolean {
  return !!dr && Array.isArray(dr.input) && Array.isArray(dr.layers) && (dr.framework === 'pytorch' || dr.framework === 'keras')
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function normalizeDraft(dr: any): Draft {
  return {
    name: typeof dr.name === 'string' ? dr.name : undefined,
    framework: dr.framework,
    importNotes: readImportNotes(dr.importNotes),
    input: dr.input.map(String),
    layers: dr.layers.map((l: DraftLayer) => ({
      id: String(l.id), type: String(l.type), params: { ...l.params }, inputConstraints: readInputConstraints(l.inputConstraints),
    })),
  }
}

export function saveState(s: State): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ v: 1, draft: s.draft, origin: s.origin, dtype: s.dtype }))
  } catch {
    /* quota or private mode: ignore */
  }
}
