import type { ExtensionState, ExtensionAction, Draft, SavedModel } from './types'
import { newId, cloneDraft, emptyErrors } from './draft'

export function saveModel(s: ExtensionState, a: Extract<ExtensionAction, { type: 'saveModel' }>): ExtensionState {
  const d = s.draft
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

export function loadSavedModel(s: ExtensionState, id: string): ExtensionState | null {
  const target = s.savedModels.find((m) => m.id === id)
  if (!target) return null
  return {
    ...s,
    activeModelId: target.id,
    draft: cloneDraft(target.draft),
    origin: cloneDraft(target.draft),
    dtype: target.dtype,
    errors: emptyErrors(),
  }
}

export function deleteModel(s: ExtensionState, id: string): ExtensionState {
  const savedModels = s.savedModels.filter((m) => m.id !== id)
  return {
    ...s,
    activeModelId: s.activeModelId === id ? null : s.activeModelId,
    savedModels,
  }
}
