import { type DType, DTYPES, type DraftValue, readImportNotes, readInputConstraints } from '@/engine'
import type { Draft, DraftLayer, SavedModel, ExtensionState, PersistedState } from './types'
import { newId, cloneDraft } from './draft'

export const STORAGE_KEY = 'nn-dims-extension:v1'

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
