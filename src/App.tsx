import { Suspense, lazy, useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { exportArchitecture } from '@/engine'
import { presets } from '@/presets'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { TooltipProvider } from '@/components/ui/tooltip'
import { InputEditor } from '@/ui/InputEditor'
import { LayerList } from '@/ui/LayerList'
import { ResultsTable } from '@/ui/ResultsTable'
import { SummaryStrip } from '@/ui/SummaryStrip'
import { Topbar } from '@/ui/Topbar'
import { ImportJsonDialog, ImportPyTorchDialog } from '@/ui/dialogs'
import { buildArchitecture, draftFromArchitecture, draftKey, initState, reducer, saveState } from '@/ui/draft'
import { useTheme } from '@/ui/theme'
import { InsideView } from '@/ui/inside/InsideView'

const Network3D = lazy(() => import('@/ui/viz3d/Network3D'))

export default function App() {
  const [state, dispatch] = useReducer(reducer, undefined, initState)
  const [theme, toggleTheme] = useTheme()
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [tab, setTab] = useState<string>('table')
  const [dialog, setDialog] = useState<'json' | 'pytorch' | null>(null)
  const [insideId, setInsideId] = useState<string | null>(null)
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
  const result = state.committed?.result ?? null
  const results = useMemo(() => new Map((result?.layers ?? []).map((l) => [l.id, l])), [result])
  // Reads the last committed result: the inside view never triggers a computation.
  const insideLayer = (insideId && results.get(insideId)) || null

  const currentArchitecture = () => {
    const { arch, errors } = buildArchitecture(state.draft)
    if (!arch) {
      flash('Cannot export: ' + errors.list[0])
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
          dispatch={dispatch}
          onToggleTheme={toggleTheme}
          onPreset={(id) => {
            const p = presets.find((x) => x.id === id)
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
        <SummaryStrip result={result} dtype={state.dtype} dirty={dirty} onDtype={(dtype) => dispatch({ type: 'setDtype', dtype })} />
        <div className="grid min-h-0 flex-1 grid-cols-[clamp(380px,30vw,460px)_minmax(0,1fr)]">
          <aside className="min-h-0 overflow-y-auto border-r-[1.5px] border-border bg-background" data-testid="left-panel">
            {state.errors.list.length > 0 && (
              <div role="alert" data-testid="parse-errors" className="m-3 mb-0 rounded-[6px_8px_7px_9px] border-[1.5px] border-destructive bg-destructive/10 p-2 text-destructive">
                <p className="font-medium">Cannot calculate: fix the fields outlined in red.</p>
                <ul className="list-disc pl-4">
                  {state.errors.list.map((e, i) => (
                    <li key={i}>{e}</li>
                  ))}
                </ul>
              </div>
            )}
            <InputEditor input={state.draft.input} firstLayerType={state.draft.layers[0]?.type} errors={state.errors.input} dispatch={dispatch} />
            <LayerList
              layers={state.draft.layers}
              errors={state.errors.layers}
              results={results}
              stale={dirty}
              framework={state.draft.framework}
              selectedId={selectedId}
              dispatch={dispatch}
              onSelect={setSelectedId}
              canUndo={!!state.undo}
            />
          </aside>
          <main className="flex min-h-0 min-w-0 flex-col">
            <Tabs value={tab} onValueChange={(v) => setTab(String(v))} className="min-h-0 flex-1 gap-0">
              <div className="flex items-center gap-3 px-3 py-2">
                <TabsList className="h-8 w-fit">
                  <TabsTrigger value="table" data-testid="tab-table" className="px-3 font-hand text-[15px] font-normal">Table</TabsTrigger>
                  <TabsTrigger value="3d" data-testid="tab-3d" className="px-3 font-hand text-[15px] font-normal">3D view</TabsTrigger>
                </TabsList>
                <p className="text-[12px] text-muted-foreground" data-testid="results-hint">
                  {tab === 'table'
                    ? 'Click a row to see how its shape and parameters are derived.'
                    : 'Drag to orbit · scroll to zoom · click a block to select its layer.'}
                </p>
              </div>
              <TabsContent value="table" className="min-h-0 overflow-auto">
                <ResultsTable result={result} dtype={state.dtype} selectedId={selectedId} onSelect={setSelectedId} onOpenInside={setInsideId} />
              </TabsContent>
              <TabsContent value="3d" className="min-h-0 overflow-hidden">
                {result && (
                  <Suspense fallback={<p className="p-4 text-muted-foreground">Loading 3D view…</p>}>
                    <Network3D result={result} theme={theme} selectedId={selectedId} onSelect={setSelectedId} onOpenInside={setInsideId} />
                  </Suspense>
                )}
              </TabsContent>
            </Tabs>
          </main>
        </div>
        {notice && (
          <div role="status" data-testid="toast" className="sketch fixed bottom-4 right-4 z-[100] bg-card px-3 py-2">
            {notice}
          </div>
        )}
        <InsideView layer={insideLayer} dtype={state.dtype} onClose={() => setInsideId(null)} />
        <ImportJsonDialog open={dialog === 'json'} onOpenChange={(o) => setDialog(o ? 'json' : null)} onApply={(d) => { dispatch({ type: 'load', draft: d, calculate: true }); flash('Architecture imported') }} />
        <ImportPyTorchDialog
          open={dialog === 'pytorch'}
          onOpenChange={(o) => setDialog(o ? 'pytorch' : null)}
          onApply={(layers, input) => {
            dispatch({ type: 'load', draft: { ...state.draft, layers, input: input ? input.map(String) : state.draft.input, name: undefined }, calculate: true })
            flash('PyTorch code imported')
          }}
        />
      </div>
    </TooltipProvider>
  )
}
