import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { exportArchitecture, pytorchImportNotes, type Unsupported } from '@/engine'
import { presets } from '@/presets'
import { guessRank } from '@/ui/layerSearch'
import {
  buildArchitecture,
  createInitialState,
  draftFromArchitecture,
  draftKey,
  listErrors,
  newId,
  reducer,
} from '../state'
import { loadPersistedState, savePersistedState } from '../storage'
import { useExtensionTheme } from '../theme'
import { ControlBar } from './ControlBar'
import { Header } from './Header'
import { InputSection } from './InputSection'
import { LayerStack } from './LayerStack'
import {
  AddLayerSheet,
  ImportJsonSheet,
  ImportPyTorchSheet,
  PresetsSheet,
  SavedModelsSheet,
} from './Sheets'
import { SummaryCard } from './SummaryCard'

type ActiveSheet = 'presets' | 'models' | 'add' | 'pytorch' | 'json' | null

export function SidePanel() {
  const [state, dispatch] = useReducer(reducer, undefined, createInitialState)
  const { resolved: theme, toggle: toggleTheme } = useExtensionTheme()
  const [sheet, setSheet] = useState<ActiveSheet>(null)
  const [skipped, setSkipped] = useState<Unsupported[]>([])
  const [notice, setNotice] = useState<string | null>(null)
  const noticeTimer = useRef<number | undefined>(undefined)
  const latestStateRef = useRef(state)
  latestStateRef.current = state

  const flash = useCallback((msg: string) => {
    setNotice(msg)
    window.clearTimeout(noticeTimer.current)
    noticeTimer.current = window.setTimeout(() => setNotice(null), 2800)
  }, [])

  // Hydrate from chrome.storage.local once on mount
  useEffect(() => {
    let alive = true
    void loadPersistedState().then((persisted) => {
      if (alive) dispatch({ type: 'hydrate', persisted })
    })
    return () => {
      alive = false
    }
  }, [])

  // Debounced autosave to chrome.storage.local (only after hydration finishes)
  useEffect(() => {
    if (!state.hydrated) return
    const t = window.setTimeout(() => {
      void savePersistedState(state)
    }, 250)
    return () => window.clearTimeout(t)
  }, [state.hydrated, state.draft, state.origin, state.dtype, state.activeModelId, state.savedModels]) // eslint-disable-line react-hooks/exhaustive-deps

  // Flush immediately when the panel hides or unloads so quick reloads never lose the latest edit
  useEffect(() => {
    const flush = () => {
      if (latestStateRef.current.hydrated) {
        void savePersistedState(latestStateRef.current)
      }
    }
    const onVisibility = () => {
      if (document.visibilityState === 'hidden') flush()
    }
    window.addEventListener('pagehide', flush)
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      window.removeEventListener('pagehide', flush)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [])

  // Global Cmd/Ctrl+Enter triggers Calculate
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
        e.preventDefault()
        dispatch({ type: 'calculate' })
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const dirty = state.committed === null || state.committed.key !== draftKey(state.draft)
  const result = state.committed?.result ?? null
  const results = useMemo(() => new Map((result?.layers ?? []).map((l) => [l.id, l])), [result])
  const fieldErrors = useMemo(() => listErrors(state.draft, state.errors), [state.draft, state.errors])
  const activeModel = useMemo(
    () => state.savedModels.find((m) => m.id === state.activeModelId) ?? null,
    [state.savedModels, state.activeModelId],
  )

  // After an explicit Calculate, scroll first problem into view without moving focus/caret
  useEffect(() => {
    if (state.attempt === 0) return
    const failedId = state.committed?.result.errors[0]?.id
    const el = fieldErrors[0]
      ? document.getElementById(fieldErrors[0].fieldId)
      : failedId
        ? document.getElementById(`layer-row-${failedId}`)
        : null
    el?.scrollIntoView({ block: 'center' })
  }, [state.attempt]) // eslint-disable-line react-hooks/exhaustive-deps

  const goToField = (fieldId: string) => {
    const el = document.getElementById(fieldId)
    el?.focus()
    if (el instanceof HTMLInputElement) el.select()
    el?.closest('[data-layer-type]')?.scrollIntoView({ block: 'center' })
  }

  const goToLayer = (id: string) => {
    document.getElementById(`layer-row-${id}`)?.scrollIntoView({ block: 'center' })
  }

  const copyJson = async () => {
    const { arch, errors } = buildArchitecture(state.draft)
    if (!arch) {
      flash('Cannot export: ' + (listErrors(state.draft, errors)[0]?.message ?? 'invalid fields'))
      return
    }
    try {
      const json = exportArchitecture(arch)
      await navigator.clipboard.writeText(json)
      flash('JSON copied to clipboard')
    } catch {
      flash('Clipboard unavailable')
    }
  }

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground" data-testid="sidepanel-root">
      <Header
        activeModelName={activeModel?.name}
        savedCount={state.savedModels.length}
        theme={theme}
        onOpenModels={() => setSheet('models')}
        onOpenPresets={() => setSheet('presets')}
        onImportPyTorch={() => setSheet('pytorch')}
        onImportJson={() => setSheet('json')}
        onCopyJson={() => void copyJson()}
        onToggleTheme={toggleTheme}
      />

      <ControlBar framework={state.draft.framework} dtype={state.dtype} dirty={dirty} dispatch={dispatch} />

      <main className="flex-1 pb-6">
        <SummaryCard result={result} dtype={state.dtype} dirty={dirty} onGoToLayer={goToLayer} />

        {fieldErrors.length > 0 && (
          <div
            role="alert"
            data-testid="parse-errors"
            className="mx-2.5 mt-2.5 rounded-[6px_8px_7px_9px] border-[1.5px] border-destructive bg-[color-mix(in_oklab,var(--destructive)_10%,var(--background))] p-2 text-[11.5px] text-destructive"
          >
            <p className="font-medium">
              Cannot calculate: fix {fieldErrors.length === 1 ? '1 field' : `${fieldErrors.length} fields`} below.
            </p>
            <ul className="mt-1 space-y-0.5">
              {fieldErrors.map((e) => (
                <li key={e.fieldId}>
                  <button
                    type="button"
                    className="cursor-pointer text-left underline decoration-dotted underline-offset-2"
                    onClick={() => goToField(e.fieldId)}
                  >
                    {e.message}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}

        {state.draft.importNotes?.length ? (
          <ul role="status" data-testid="pytorch-import-notes" className="list-disc space-y-0.5 border-b border-amber-500/70 bg-amber-300/20 py-2 pl-7 pr-3 text-amber-900 dark:text-amber-200">
            {state.draft.importNotes.map((note) => <li key={note}>{note}</li>)}
          </ul>
        ) : null}
        {skipped.length > 0 && (
          <div
            role="status"
            data-testid="import-skipped"
            className="mx-2.5 mt-2.5 rounded-[6px_8px_7px_9px] border-[1.5px] border-amber-500/70 bg-amber-300/20 p-2 text-[11.5px] text-amber-900 dark:text-amber-200"
          >
            <div className="flex items-start justify-between gap-2">
              <details className="min-w-0 flex-1">
                <summary className="cursor-pointer font-medium">
                  {skipped.length} {skipped.length === 1 ? 'line' : 'lines'} skipped on import
                </summary>
                <ul className="mt-1 space-y-0.5 font-mono text-[11px]">
                  {skipped.map((u, i) => (
                    <li key={i} className="break-all">
                      L{u.line}: {u.text} · {u.reason}
                    </li>
                  ))}
                </ul>
              </details>
              <button
                type="button"
                onClick={() => setSkipped([])}
                className="cursor-pointer underline decoration-dotted underline-offset-2"
              >
                Dismiss
              </button>
            </div>
          </div>
        )}

        <InputSection
          input={state.draft.input}
          firstLayerType={state.draft.layers[0]?.type}
          errors={state.errors.input}
          dispatch={dispatch}
        />

        <LayerStack
          layers={state.draft.layers}
          errors={state.errors.layers}
          results={results}
          stale={dirty}
          framework={state.draft.framework}
          dtype={state.dtype}
          dispatch={dispatch}
          onOpenAdd={() => setSheet('add')}
        />
      </main>

      {notice && (
        <div
          role="status"
          data-testid="toast"
          className="sketch fixed bottom-3 right-3 z-50 bg-card px-2.5 py-1.5 text-[11.5px]"
        >
          {notice}
        </div>
      )}

      {sheet === 'presets' && (
        <PresetsSheet
          onSelect={(presetId) => {
            const p = presets.find((x) => x.id === presetId)
            setSkipped([])
            if (p) {
              dispatch({ type: 'load', draft: draftFromArchitecture(p.architecture), calculate: true })
            }
          }}
          onClose={() => setSheet(null)}
        />
      )}

      {sheet === 'models' && (
        <SavedModelsSheet
          savedModels={state.savedModels}
          activeModelId={state.activeModelId}
          defaultName={activeModel?.name ?? state.draft.name ?? `Model ${state.savedModels.length + 1}`}
          onSave={(name, asNew) => {
            dispatch({ type: 'saveModel', name, asNew })
            flash(`Saved “${name}”`)
          }}
          onSwitch={(id) => {
            setSkipped([])
            dispatch({ type: 'switchModel', id })
          }}
          onDelete={(id) => {
            dispatch({ type: 'deleteModel', id })
            flash('Saved model deleted')
          }}
          onClose={() => setSheet(null)}
        />
      )}

      {sheet === 'add' && (
        <AddLayerSheet
          rank={guessRank(state.draft.input.length, state.draft.layers)}
          onAdd={(layerType) => {
            const id = newId()
            dispatch({ type: 'addLayer', layerType, id })
            requestAnimationFrame(() => {
              const row = document.getElementById(`layer-row-${id}`)
              const field = row?.querySelector<HTMLElement>('input.field, select.field[id]')
              field?.focus()
              if (field instanceof HTMLInputElement && field.type === 'text') field.select()
              row?.scrollIntoView({ block: 'nearest' })
            })
          }}
          onClose={() => setSheet(null)}
        />
      )}

      {sheet === 'pytorch' && (
        <ImportPyTorchSheet
          currentInput={state.draft.input}
          onApply={(layers, input, report) => {
            dispatch({ type: 'load', draft: { ...state.draft, layers, input, framework: 'pytorch', name: undefined, importNotes: pytorchImportNotes(report) }, calculate: true })
            setSkipped(report.unsupported)
            flash(`${layers.length} ${layers.length === 1 ? 'layer' : 'layers'} imported`)
          }}
          onClose={() => setSheet(null)}
        />
      )}

      {sheet === 'json' && (
        <ImportJsonSheet
          onApply={(draft) => {
            setSkipped([])
            dispatch({ type: 'load', draft, calculate: true })
            flash('Architecture imported')
          }}
          onCopyCurrent={() => void copyJson()}
          onClose={() => setSheet(null)}
        />
      )}
    </div>
  )
}
