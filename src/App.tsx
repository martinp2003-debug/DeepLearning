import { Suspense, lazy, useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { exportArchitecture, pytorchImportNotes, type Unsupported } from '@/engine'
import { presetInfo, presets } from '@/presets'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { TooltipProvider } from '@/components/ui/tooltip'
import { InputEditor } from '@/ui/InputEditor'
import { LayerList } from '@/ui/LayerList'
import { ResultsTable } from '@/ui/ResultsTable'
import { SummaryStrip } from '@/ui/SummaryStrip'
import { Topbar } from '@/ui/Topbar'
import { ImportJsonDialog, ImportPyTorchDialog } from '@/ui/dialogs'
import { buildArchitecture, draftFromArchitecture, draftKey, initState, listErrors, reducer, saveState } from '@/ui/draft'
import { useTheme } from '@/ui/theme'
import { Intro } from '@/ui/Intro'
import { KeyIdeaBar } from '@/ui/KeyIdeaBar'
import { ColorKey } from '@/ui/ColorKey'
import { NO_KEY_BLOCKS } from '@/ui/palette'
import { readTab, writeTab, type ResultsTab } from '@/ui/preferences'
import { InsideView } from '@/ui/inside/InsideView'
import { DemoPlayer, type DemoState } from '@/ui/demo/DemoPlayer'
import { findExample } from '@/ui/demo/match'

const Network3D = lazy(() => import('@/ui/viz3d/Network3D'))

export default function App() {
  const [state, dispatch] = useReducer(reducer, undefined, initState)
  const [theme, toggleTheme] = useTheme()
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [tab, setTabState] = useState<ResultsTab>(readTab)
  const setTab = (t: ResultsTab) => { setTabState(t); writeTab(t) }
  const [moreColumns, setMoreColumns] = useState(false)
  const [dialog, setDialog] = useState<'json' | 'pytorch' | null>(null)
  const [insideId, setInsideId] = useState<string | null>(null)
  const [exampleOpen, setExampleOpen] = useState(false)
  const [demo, setDemo] = useState<DemoState | null>(null)
  const onDemoStep = useCallback((d: DemoState | null) => {
    setDemo(d)
    setSelectedId(d?.layerId ?? null)
  }, [])
  const [skipped, setSkipped] = useState<Unsupported[]>([])
  const [notice, setNotice] = useState<string | null>(null)
  const noticeTimer = useRef<number | undefined>(undefined)

  const flash = useCallback((m: string) => {
    setNotice(m)
    window.clearTimeout(noticeTimer.current)
    noticeTimer.current = window.setTimeout(() => setNotice(null), 3500)
  }, [])

  // Global Cmd/Ctrl+Enter
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
        e.preventDefault()
        dispatch({ type: 'calculate' })
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])

  // Debounced autosave
  useEffect(() => {
    const t = window.setTimeout(() => saveState(state), 400)
    return () => window.clearTimeout(t)
  }, [state.draft, state.dtype]) // eslint-disable-line react-hooks/exhaustive-deps

  const dirty = state.committed === null || state.committed.key !== draftKey(state.draft)
  const edited = draftKey(state.draft) !== draftKey(state.origin)
  const result = state.committed?.result ?? null
  const results = useMemo(() => new Map((result?.layers ?? []).map((l) => [l.id, l])), [result])
  // Reads the last committed result: the inside view never triggers a computation.
  const insideLayer = (insideId && results.get(insideId)) || null
  const example = useMemo(() => findExample(state.committed?.arch), [state.committed?.arch])

  const model = presetInfo(state.draft.name)
  const keyBlocks = model?.idea.blocks ?? NO_KEY_BLOCKS

  const fieldErrors = useMemo(() => listErrors(state.draft, state.errors), [state.draft, state.errors])

  const goToField = (fieldId: string) => {
    const el = document.getElementById(fieldId)
    el?.focus()
    if (el instanceof HTMLInputElement) el.select()
    el?.closest('[data-layer-type]')?.scrollIntoView({ block: 'center' })
  }
  const goToLayer = (id: string) => {
    setSelectedId(id)
    document.getElementById(`layer-row-${id}`)?.scrollIntoView({ block: 'center' })
  }
  // After an explicit Calculate, bring the first problem into view. Focus and caret stay where they are.
  useEffect(() => {
    if (state.attempt === 0) return
    const failed = state.committed?.result.errors[0]?.id
    const target = fieldErrors[0] ? document.getElementById(fieldErrors[0].fieldId) : failed ? document.getElementById(`layer-row-${failed}`) : null
    target?.scrollIntoView({ block: 'center' })
  }, [state.attempt]) // eslint-disable-line react-hooks/exhaustive-deps

  const currentArchitecture = () => {
    const { arch, errors } = buildArchitecture(state.draft)
    if (!arch) {
      flash('Cannot export: ' + listErrors(state.draft, errors)[0].message)
      return null
    }
    return arch
  }
  const exportText = () => {
    const arch = currentArchitecture()
    if (!arch) return null
    try {
      return exportArchitecture(arch)
    } catch (e) {
      flash('Export failed: ' + (e instanceof Error ? e.message : String(e)))
      return null
    }
  }

  return (
    <TooltipProvider delay={300}>
      <div className="flex h-screen flex-col overflow-hidden">
        <Topbar
          framework={state.draft.framework}
          theme={theme}
          dirty={dirty}
          modelName={state.draft.layers.length ? state.draft.name : undefined}
          edited={edited}
          dispatch={dispatch}
          onToggleTheme={toggleTheme}
          onPreset={(id) => {
            const p = presets.find((x) => x.id === id)
            setSkipped([])
            if (p) dispatch({ type: 'load', draft: draftFromArchitecture(p.architecture), calculate: true })
          }}
          onImportJson={() => setDialog('json')}
          onImportPyTorch={() => setDialog('pytorch')}
          onExportDownload={() => {
            const t = exportText()
            if (!t) return
            const a = document.createElement('a')
            a.href = URL.createObjectURL(new Blob([t], { type: 'application/json' }))
            a.download = `${(state.draft.name ?? 'architecture').replace(/[^\w-]+/g, '_')}.json`
            a.click()
            URL.revokeObjectURL(a.href)
          }}
          onExportCopy={async () => {
            const t = exportText()
            if (!t) return
            try {
              await navigator.clipboard.writeText(t)
              flash('JSON copied to clipboard')
            } catch {
              flash('Clipboard unavailable')
            }
          }}
        />
        <SummaryStrip result={result} dtype={state.dtype} onGoToLayer={goToLayer} onDtype={(dtype) => dispatch({ type: 'setDtype', dtype })} />
        <div className="grid min-h-0 flex-1 grid-cols-[clamp(380px,30vw,460px)_minmax(0,1fr)]">
          <aside className="min-h-0 overflow-y-auto border-r-[1.5px] border-border bg-background" data-testid="left-panel">
            {fieldErrors.length > 0 && (
              <div role="alert" data-testid="parse-errors" className="sticky top-0 z-20 border-b-[1.5px] border-destructive bg-[color-mix(in_oklab,var(--destructive)_10%,var(--background))] px-3 py-2 text-destructive">
                <p className="font-medium">
                  Cannot calculate: {fieldErrors.length === 1 ? 'one field needs' : `${fieldErrors.length} fields need`} fixing. The table still shows the previous results.
                </p>
                <ul className="mt-0.5 max-h-28 overflow-y-auto">
                  {fieldErrors.map((e) => (
                    <li key={e.fieldId}>
                      <button type="button" className="text-left underline decoration-dotted underline-offset-2 hover:decoration-solid" data-testid={`error-link-${e.fieldId}`} onClick={() => goToField(e.fieldId)}>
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
              <div role="status" data-testid="import-skipped" className="border-b-[1.5px] border-amber-500/70 bg-amber-300/20 px-3 py-2 text-amber-900 dark:text-amber-200">
                <div className="flex items-start gap-2">
                  <details className="min-w-0 flex-1">
                    <summary className="cursor-pointer font-medium">{skipped.length} {skipped.length === 1 ? 'line' : 'lines'} skipped</summary>
                    <ul className="mt-1 max-h-32 space-y-0.5 overflow-y-auto">
                      {skipped.map((u, i) => (
                        <li key={i} className="font-mono text-[12px] break-all">
                          <span className="opacity-80">Line {u.line}:</span> {u.text} · {u.reason}
                        </li>
                      ))}
                    </ul>
                  </details>
                  <button type="button" className="underline decoration-dotted underline-offset-2" data-testid="import-skipped-dismiss" onClick={() => setSkipped([])}>
                    Dismiss
                  </button>
                </div>
              </div>
            )}
            <InputEditor input={state.draft.input} firstLayerType={state.draft.layers[0]?.type} errors={state.errors.input} dispatch={dispatch} />
            <LayerList
              layers={state.draft.layers}
              errors={state.errors.layers}
              results={results}
              stale={dirty}
              framework={state.draft.framework}
              keyBlocks={keyBlocks}
              selectedId={selectedId}
              dispatch={dispatch}
              onSelect={setSelectedId}
              undo={state.undo}
              inputRank={state.draft.input.length}
            />
          </aside>
          <main className="flex min-h-0 min-w-0 flex-col">
            <Tabs value={tab} onValueChange={(v) => setTab(v === 'table' ? 'table' : '3d')} className="min-h-0 flex-1 gap-0">
              <div className="flex items-center gap-3 px-3 py-2">
                <TabsList className="h-8 w-fit">
                  <TabsTrigger value="3d" data-testid="tab-3d" className="px-3 font-hand text-[15px] font-normal">3D view</TabsTrigger>
                  <TabsTrigger value="table" data-testid="tab-table" className="px-3 font-hand text-[15px] font-normal">Table</TabsTrigger>
                </TabsList>
                <ColorKey />
                <div className="flex-1" />
                {example && (
                  <button type="button" className="btn" aria-pressed={exampleOpen} onClick={() => { if (!exampleOpen) setTabState('3d'); setExampleOpen((v) => !v) }} data-testid="example-button" title="Play a concrete input through this network">
                    ▶ Demo
                  </button>
                )}
                {tab === 'table' && !!result?.layers.length && (
                  <button type="button" className="btn" aria-pressed={moreColumns} onClick={() => setMoreColumns((v) => !v)} data-testid="more-columns">
                    {moreColumns ? 'Fewer columns' : 'More columns'}
                  </button>
                )}
                {dirty && (
                  <span data-testid="dirty-indicator" role="status" className="flex shrink-0 items-center gap-1.5 rounded-[6px_8px_7px_9px] border-[1.5px] border-amber-500/70 bg-amber-300/20 px-2 py-0.5 text-[12px] text-amber-900 dark:text-amber-200">
                    <span className="size-2 rounded-full bg-amber-500" /> Results are out of date: press Calculate
                  </span>
                )}
              </div>
              <Intro />
              {model && state.draft.layers.length > 0 && <KeyIdeaBar key={model.preset.id} model={model} />}
              <TabsContent value="table" className="results-panel min-h-0 overflow-x-hidden overflow-y-auto" data-testid="results-panel">
                <ResultsTable result={result} previous={state.committed?.previous} otherFramework={state.committed?.otherFramework} pendingLayers={dirty ? state.draft.layers.length : 0} dtype={state.dtype} keyBlocks={keyBlocks} moreColumns={moreColumns} selectedId={selectedId} onSelect={setSelectedId} onOpenInside={setInsideId} />
              </TabsContent>
              <TabsContent value="3d" className="min-h-0 overflow-hidden">
                {result && (
                  <Suspense fallback={<p className="p-4 text-muted-foreground">Loading 3D view…</p>}>
                    <Network3D result={result} theme={theme} keyBlocks={keyBlocks} demo={exampleOpen ? demo : null} selectedId={selectedId} onSelect={setSelectedId} onOpenInside={setInsideId} />
                  </Suspense>
                )}
              </TabsContent>
            </Tabs>
            {example && exampleOpen && result && (
              <DemoPlayer key={example.example.presetId} match={example} result={result} onStep={onDemoStep} compact={tab === '3d'} onClose={() => setExampleOpen(false)} />
            )}
          </main>
        </div>
        {notice && (
          <div role="status" data-testid="toast" className="sketch fixed bottom-4 right-4 z-[100] bg-card px-3 py-2">
            {notice}
          </div>
        )}
        <InsideView layer={insideLayer} dtype={state.dtype} theme={theme} onClose={() => setInsideId(null)} />
        <ImportJsonDialog open={dialog === 'json'} onOpenChange={(o) => setDialog(o ? 'json' : null)} onApply={(d) => { setSkipped([]); dispatch({ type: 'load', draft: d, calculate: true }); flash('Architecture imported') }} />
        <ImportPyTorchDialog
          open={dialog === 'pytorch'}
          onOpenChange={(o) => setDialog(o ? 'pytorch' : null)}
          currentInput={state.draft.input}
          onApply={(layers, input, report) => {
            dispatch({ type: 'load', draft: { ...state.draft, layers, input, framework: 'pytorch', name: undefined, importNotes: pytorchImportNotes(report) }, calculate: true })
            setSkipped(report.unsupported)
            flash(`${layers.length} ${layers.length === 1 ? 'layer' : 'layers'} imported`)
          }}
        />
      </div>
    </TooltipProvider>
  )
}
