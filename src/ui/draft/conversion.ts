import type { ErrorMap, DraftLayer, Draft, FieldError } from './types'
import { type ParamValue, type DraftValue, getLayerDef, toDraft, defaultParams, type LayerInstance, type Architecture, parseParams } from '@/engine'
import { inputLabels } from './inputLabels'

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

export const draftKey = (d: Draft) => JSON.stringify([d.framework, d.input, d.layers])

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
      Object.entries(errors.layers[l.id] ?? {}).map(([key, m]) => ({ message: `Layer ${i + 1} (${l.type}) · ${m}`, fieldId: `param-${l.id}-${key}`, layerId: l.id })),
    ),
  ]
}
