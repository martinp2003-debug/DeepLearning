import type { ExtensionState, ErrorMap, ExtensionAction, Draft } from './types'
import { buildArchitecture, emptyErrors, draftKey, draftFromArchitecture, cloneDraft, newId, draftParamsFor } from './draft'
import { runArchitecture } from '@/engine'
import { referenceCnn } from '@/presets'
import { saveModel, loadSavedModel, deleteModel } from './models'

function calculate(s: ExtensionState): ExtensionState {
  const { arch, errors } = buildArchitecture(s.draft)
  if (!arch) return { ...s, errors }
  const result = runArchitecture(arch)
  return {
    ...s,
    errors: emptyErrors(),
    committed: { key: draftKey(s.draft), arch, result },
  }
}

export function createInitialState(): ExtensionState {
  const draft = draftFromArchitecture(referenceCnn)
  return calculate({
    hydrated: false,
    activeModelId: null,
    draft,
    origin: cloneDraft(draft),
    dtype: 'fp32',
    committed: null,
    errors: emptyErrors(),
    savedModels: [],
    attempt: 0,
  })
}

function withoutError(errors: ErrorMap, id: string, key: string): ErrorMap {
  if (!errors.layers[id]?.[key]) return errors
  const { [key]: _drop, ...rest } = errors.layers[id]
  return { ...errors, layers: { ...errors.layers, [id]: rest } }
}

export function reducer(s: ExtensionState, a: ExtensionAction): ExtensionState {
  const setDraft = (draft: Draft, errors = s.errors): ExtensionState => ({ ...s, draft, errors })
  const d = s.draft

  switch (a.type) {
    case 'hydrate': {
      if (!a.persisted) return { ...s, hydrated: true }
      const next: ExtensionState = {
        ...s,
        hydrated: true,
        activeModelId: a.persisted.activeModelId,
        draft: cloneDraft(a.persisted.draft),
        origin: cloneDraft(a.persisted.origin),
        dtype: a.persisted.dtype,
        savedModels: a.persisted.savedModels.map((m) => ({ ...m, draft: cloneDraft(m.draft) })),
        committed: null,
        errors: emptyErrors(),
      }
      return calculate(next)
    }
    case 'calculate':
      return calculate({ ...s, attempt: s.attempt + 1 })
    case 'setInput': {
      const input = d.input.slice()
      input[a.index] = a.value
      const { [a.index]: _x, ...restIn } = s.errors.input
      return setDraft({ ...d, input }, { ...s.errors, input: restIn })
    }
    case 'addDim':
      return setDraft({ ...d, input: [...d.input, '1'] })
    case 'removeDim':
      return setDraft({ ...d, input: d.input.filter((_, i) => i !== a.index) }, { ...s.errors, input: {} })
    case 'setParam':
      return setDraft(
        {
          ...d,
          layers: d.layers.map((l) => (l.id === a.id ? { ...l, params: { ...l.params, [a.key]: a.value } } : l)),
        },
        withoutError(s.errors, a.id, a.key),
      )
    case 'setFramework':
      return setDraft({ ...d, framework: a.framework })
    case 'setDtype':
      return { ...s, dtype: a.dtype }
    case 'addLayer':
      return setDraft({
        ...d,
        layers: [...d.layers, { id: a.id ?? newId(), type: a.layerType, inputConstraints: undefined, params: draftParamsFor(a.layerType) }],
      })
    case 'removeLayer':
      return setDraft({ ...d, layers: d.layers.filter((l) => l.id !== a.id) })
    case 'moveLayer': {
      const i = d.layers.findIndex((l) => l.id === a.id)
      const j = i + a.dir
      if (i < 0 || j < 0 || j >= d.layers.length) return s
      const layers = d.layers.slice()
      ;[layers[i], layers[j]] = [layers[j], layers[i]]
      return setDraft({ ...d, layers })
    }
    case 'changeType':
      return setDraft(
        {
          ...d,
          layers: d.layers.map((l) =>
            l.id === a.id ? { ...l, type: a.layerType, inputConstraints: undefined, params: draftParamsFor(a.layerType) } : l,
          ),
        },
        { ...s.errors, layers: { ...s.errors.layers, [a.id]: {} } },
      )
    case 'load': {
      const next: ExtensionState = {
        ...s,
        activeModelId: null,
        draft: cloneDraft(a.draft),
        origin: cloneDraft(a.draft),
        errors: emptyErrors(),
      }
      return a.calculate ? calculate(next) : next
    }
    case 'reset':
      return calculate({ ...s, draft: cloneDraft(s.origin), errors: emptyErrors() })
    case 'clearLayers':
      return calculate({ ...s, draft: { ...d, layers: [], importNotes: undefined }, errors: emptyErrors() })
    case 'saveModel':
      return saveModel(s, a)
    case 'switchModel': {
      const next = loadSavedModel(s, a.id)
      return next ? calculate(next) : s
    }
    case 'deleteModel':
      return deleteModel(s, a.id)
  }
}
