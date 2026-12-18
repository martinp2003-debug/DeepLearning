import type { DraftValue, Framework, Architecture, LayerInstance, RunResult, DType } from '@/engine'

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
