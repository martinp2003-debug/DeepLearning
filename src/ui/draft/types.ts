import type { DraftValue, Framework, LayerInstance, LayerResult, Architecture, RunResult, DType } from '@/engine'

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
  /** Layer that owns the field. Undefined: the input tensor. */
  layerId?: string
}

/** What Undo brings back, and what it undoes. */
export interface UndoPoint {
  draft: Draft
  /** What Reset restored at that time. */
  origin: Draft
  label: 'clear' | 'reset' | 'delete' | 'edits' | 'replace'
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
  /** Start an empty network on this input. */
  | { type: 'create'; input: string[] }
  | { type: 'reset' }
  | { type: 'clearLayers' }
  | { type: 'undoReset' }
