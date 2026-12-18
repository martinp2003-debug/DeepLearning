/**
 * Conversion between draft (raw strings typed by the user) and committed values.
 * The UI keeps drafts as strings so that empty / partial input never breaks typing.
 */
import type { LayerDef, ParamDef, ParamValue } from './types'

export type DraftValue = string | boolean

export function defaultParams(def: LayerDef): Record<string, ParamValue> {
  const out: Record<string, ParamValue> = {}
  for (const p of def.params) out[p.key] = structuredClone(p.default)
  return out
}

export function toDraft(value: ParamValue): DraftValue {
  if (typeof value === 'boolean') return value
  if (Array.isArray(value)) return value.join(', ')
  return String(value)
}

export type ParseResult = { ok: true; value: ParamValue } | { ok: false; error: string }

export function parseParam(def: ParamDef, raw: DraftValue | ParamValue | undefined): ParseResult {
  if (raw === undefined) return { ok: true, value: structuredClone(def.default) }
  switch (def.kind) {
    case 'bool':
      if (typeof raw === 'boolean') return { ok: true, value: raw }
      if (raw === 'true' || raw === 'false') return { ok: true, value: raw === 'true' }
      return { ok: false, error: `${def.label} must be true or false` }
    case 'enum': {
      const s = String(raw)
      if (def.options?.includes(s)) return { ok: true, value: s }
      return { ok: false, error: `${def.label}: “${s}” is not an available choice. Use one of ${def.options?.join(', ')}.` }
    }
    case 'int':
    case 'float': {
      if (typeof raw === 'number') return checkRange(def, raw)
      const s = String(raw).trim().replace(',', '.')
      if (s === '') return { ok: false, error: `${def.label} is empty: enter ${expected(def)}` }
      const v = Number(s)
      if (!Number.isFinite(v)) return { ok: false, error: `${def.label}: “${s}” is not a number, enter ${expected(def)}` }
      if (def.kind === 'int' && !Number.isInteger(v)) return { ok: false, error: `${def.label}: “${s}” is not a whole number, enter ${expected(def)}` }
      return checkRange(def, v)
    }
    case 'ints': {
      const parts: number[] = Array.isArray(raw)
        ? (raw as number[])
        : typeof raw === 'number'
          ? [raw]
          : String(raw)
              .split(/[,;x×\s]+/)
              .filter((p) => p !== '')
              .map(Number)
      if (parts.length === 0) return { ok: false, error: `${def.label} is empty: enter ${expected(def)}` }
      for (const v of parts) {
        if (!Number.isInteger(v)) return { ok: false, error: `${def.label}: “${Array.isArray(raw) ? raw.join(', ') : raw}” is not valid, enter ${expected(def)}` }
        const r = checkRange(def, v)
        if (!r.ok) return r
      }
      return { ok: true, value: parts.length === 1 ? parts[0] : parts }
    }
  }
}

/** "a whole number ≥ 1", "whole numbers ≥ 1 such as 3 or 3,5"… */
function expected(def: ParamDef): string {
  const min = def.min !== undefined ? ` ≥ ${def.min}` : ''
  if (def.kind === 'ints') return `a whole number${min}, or one per dimension such as 3,5`
  return `${def.kind === 'int' ? 'a whole number' : 'a number'}${min}`
}

function checkRange(def: ParamDef, v: number): ParseResult {
  if (def.min !== undefined && v < def.min) return { ok: false, error: `${def.label} must be at least ${def.min} (got ${v})` }
  if (def.max !== undefined && v > def.max) return { ok: false, error: `${def.label} must be at most ${def.max} (got ${v})` }
  return { ok: true, value: v }
}

/** Parse a whole parameter record; unknown keys are dropped, missing keys get defaults. */
export function parseParams(
  def: LayerDef,
  raw: Record<string, DraftValue | ParamValue>,
): { params: Record<string, ParamValue>; errors: Record<string, string> } {
  const params: Record<string, ParamValue> = {}
  const errors: Record<string, string> = {}
  for (const p of def.params) {
    const r = parseParam(p, raw[p.key])
    if (r.ok) params[p.key] = r.value
    else errors[p.key] = r.error
  }
  return { params, errors }
}
