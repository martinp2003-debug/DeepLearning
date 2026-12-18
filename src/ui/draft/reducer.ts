import type { State, LayerFigures, ErrorMap, Action, Draft, UndoPoint } from './types'
import { buildArchitecture, emptyErrors, draftKey, newId, draftParamsFor } from './conversion'
import { runArchitecture, type RunResult } from '@/engine'

/** Name of a network built from nothing: it must not keep the key idea and loss of a preset. */
const OWN_MODEL = 'My model'

export function calculate(s: State): State {
  const { arch, errors } = buildArchitecture(s.draft)
  if (!arch) return { ...s, errors } // keep last results
  const result = runArchitecture(arch)
  const other = runArchitecture({ ...arch, framework: arch.framework === 'pytorch' ? 'keras' : 'pytorch' })
  return { ...s, errors: emptyErrors(), committed: { key: draftKey(s.draft), arch, result, otherFramework: figures(other) } }
}

const figures = (r: RunResult) => new Map<string, LayerFigures>(r.layers.filter((l) => l.output).map((l) => [l.id, l]))

/** Calculate after an edit: keeps the figures of the last run, unless nothing changed since. */
function recalculate(s: State): State {
  const next = calculate({ ...s, attempt: s.attempt + 1 })
  if (!s.committed || !next.committed || next.committed === s.committed) return next
  const previous = next.committed.key === s.committed.key ? s.committed.previous : figures(s.committed.result)
  return { ...next, committed: { ...next.committed, previous } }
}

function withoutError(errors: ErrorMap, id: string, key: string): ErrorMap {
  if (!errors.layers[id]?.[key]) return errors
  const { [key]: _drop, ...rest } = errors.layers[id]
  return { ...errors, layers: { ...errors.layers, [id]: rest } }
}

/** Adding a layer shows its effect at once. With an invalid field somewhere, it waits for Calculate like any edit. */
function calculateIfValid(s: State): State {
  const next = recalculate(s)
  return next.committed === s.committed ? s : { ...next, attempt: s.attempt }
}

export function reducer(s: State, a: Action): State {
  const setDraft = (draft: Draft, errors = s.errors): State => ({ ...s, draft, errors })
  const d = s.draft
  const withUndo = (label: UndoPoint['label'], next: State): State => ({ ...next, undo: { draft: d, origin: s.origin, label, after: next.draft } })
  switch (a.type) {
    case 'calculate':
      return recalculate(s)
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
        { ...d, layers: d.layers.map((l) => (l.id === a.id ? { ...l, params: { ...l.params, [a.key]: a.value } } : l)) },
        withoutError(s.errors, a.id, a.key),
      )
    case 'setFramework':
      return setDraft({ ...d, framework: a.framework })
    case 'setDtype':
      return { ...s, dtype: a.dtype }
    case 'addLayer':
      return calculateIfValid(setDraft({ ...d, layers: [...d.layers, { id: a.id ?? newId(), type: a.layerType, inputConstraints: undefined, params: draftParamsFor(a.layerType) }] }))
    case 'removeLayer':
      return withUndo('delete', { ...s, draft: { ...d, layers: d.layers.filter((l) => l.id !== a.id) } })
    case 'duplicateLayer': {
      const i = d.layers.findIndex((l) => l.id === a.id)
      if (i < 0) return s
      const copy = { ...d.layers[i], id: a.newId ?? newId(), params: { ...d.layers[i].params } }
      const layers = d.layers.slice()
      layers.splice(i + 1, 0, copy)
      return calculateIfValid(setDraft({ ...d, layers }))
    }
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
        { ...d, layers: d.layers.map((l) => (l.id === a.id ? { ...l, type: a.layerType, inputConstraints: undefined, params: draftParamsFor(a.layerType) } : l)) },
        { ...s.errors, layers: { ...s.errors.layers, [a.id]: {} } },
      )
    case 'load': {
      const loaded = { ...s, draft: a.draft, origin: a.draft, undo: undefined, errors: emptyErrors() }
      // Replacing a network that was changed or built by hand can be undone.
      const next = draftKey(d) === draftKey(s.origin) ? loaded : withUndo('replace', loaded)
      return a.calculate ? calculate(next) : next
    }
    case 'create': {
      const blank: Draft = { name: OWN_MODEL, framework: d.framework, input: a.input, layers: [] }
      const next = { ...s, draft: blank, origin: blank, undo: undefined, errors: emptyErrors() }
      return calculate(draftKey(d) === draftKey(s.origin) ? next : withUndo('replace', next))
    }
    case 'reset':
      return calculate(withUndo('reset', { ...s, draft: s.origin, errors: emptyErrors() }))
    case 'clearLayers':
      return calculate(withUndo('clear', { ...s, draft: { ...d, name: OWN_MODEL, layers: [], importNotes: undefined }, errors: emptyErrors() }))
    case 'undoReset': {
      if (!s.undo) return s
      const back = { ...s, draft: s.undo.draft, origin: s.undo.origin, undo: undefined, errors: emptyErrors() }
      // Work done since the undone action is kept behind a second Undo instead of being lost.
      const next = d === s.undo.after ? back : withUndo('edits', back)
      // Bringing one layer back is an edit: like any edit, it waits for Calculate.
      return s.undo.label === 'delete' ? next : calculate(next)
    }
  }
}
