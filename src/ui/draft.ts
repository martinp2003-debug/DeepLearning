/**
 * Draft state (raw strings typed by the user) and its reducer.
 * The engine only ever sees values produced by `buildArchitecture`, called on Calculate.
 */

export type { DraftLayer, Draft, ErrorMap, FieldError, UndoPoint, LayerFigures, Committed, State, Action } from './draft/types'
export { emptyErrors, newId, draftParamsFor, draftFromLayers, draftFromArchitecture, draftKey, buildArchitecture, listErrors } from './draft/conversion'
export { DIM_NAMES, inputLabels } from './draft/inputLabels'
export { reducer } from './draft/reducer'
export { STORAGE_KEY, hasSavedNetwork, initState, saveState } from './draft/persistence'
