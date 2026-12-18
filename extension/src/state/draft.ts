import type { ErrorMap, DraftLayer, Draft, FieldError } from './types'
import { type ParamValue, type DraftValue, getLayerDef, toDraft, defaultParams, type LayerInstance, type Architecture, parseParams } from '@/engine'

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
