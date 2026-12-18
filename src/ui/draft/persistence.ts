import type { State, Draft, DraftLayer } from './types'
import { draftFromArchitecture, emptyErrors } from './conversion'
import { referenceCnn } from '@/presets'
import { readImportNotes, readInputConstraints, type DType } from '@/engine'
import { calculate } from './reducer'

/* ---------- persistence ---------- */
export const STORAGE_KEY = 'nn-dims:v1'

/** A network was saved in this browser. */
export function hasSavedNetwork(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) !== null
  } catch {
    return false
  }
}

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
      id: String(l.id),
      type: String(l.type),
      params: { ...l.params },
      inputConstraints: readInputConstraints(l.inputConstraints),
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
