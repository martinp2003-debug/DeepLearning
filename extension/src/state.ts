/**
 * Pure state, validation, reducer, and chrome.storage.local serialization for the Chrome extension.
 * Mirrors the web app's UX contract: raw draft strings, no computation while typing,
 * explicit Calculate commits values to the engine.
 */

export { STORAGE_KEY, serializeState, deserializeState } from './state/persistence'
export type { DraftLayer, Draft, ErrorMap, FieldError, Committed, SavedModel, PersistedState, ExtensionState, ExtensionAction } from './state/types'
export { emptyErrors, newId, draftParamsFor, draftFromLayers, draftFromArchitecture, cloneDraft, draftKey, DIM_NAMES, inputLabels, listErrors, buildArchitecture } from './state/draft'
export { createInitialState, reducer } from './state/reducer'
