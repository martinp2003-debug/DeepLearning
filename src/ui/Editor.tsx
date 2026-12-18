import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState, type Dispatch } from 'react'
import { flushSync } from 'react-dom'
import { PanelLeft } from 'lucide-react'
import { exportArchitecture, pytorchImportNotes, type Unsupported } from '@/engine'
import { presetInfo } from '@/presets'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { InputEditor } from '@/ui/InputEditor'
import { LayerList } from '@/ui/LayerList'
import { ResultsTable } from '@/ui/ResultsTable'
import { SummaryStrip } from '@/ui/SummaryStrip'
import { Topbar } from '@/ui/Topbar'
import { ImportJsonDialog, ImportPyTorchDialog } from '@/ui/dialogs'
import { buildArchitecture, draftKey, listErrors, type Action, type State } from '@/ui/draft'
import { useLayerListFocus } from '@/ui/layer-list/useLayerListFocus'
import type { Theme } from '@/ui/theme'
import { Intro } from '@/ui/Intro'
import { KeyIdeaBar } from '@/ui/KeyIdeaBar'
import { ColorKey } from '@/ui/ColorKey'
import { NO_KEY_BLOCKS } from '@/ui/palette'
import { readPanel, readTab, writePanel, writeTab, type ResultsTab } from '@/ui/preferences'
import { InsideView } from '@/ui/inside/InsideView'
import { DemoPlayer, type DemoState } from '@/ui/demo/DemoPlayer'
import { findExample } from '@/ui/demo/match'

const Network3D = lazy(() => import('@/ui/viz3d/Network3D'))

/** `openId` of the input tensor: at most one thing is unfolded in the panel. */
export const INPUT_CARD = '__input__'

interface Props {
  state: State
  dispatch: Dispatch<Action>
  theme: Theme
  onToggleTheme: () => void
  onHome: () => void
  /** Card unfolded on arrival. */
  initialOpenId: string | null
}

/** The workspace of one network. Its view state (selection, dialogs, demo) ends when the user goes Home. */
export function Editor({ state, dispatch, theme, onToggleTheme, onHome, initialOpenId }: Props) {
  const [openId, setOpenId] = useState(initialOpenId)
  const [panel, setPanelState] = useState(readPanel)
  const setPanel = (shown: boolean) => { setPanelState(shown); writePanel(shown) }
  const [ideaOpen, setIdeaOpen] = useState(false)
  const openLoss = useCallback(() => setIdeaOpen(true), [])
  const layerActions = useLayerListFocus(state.draft.layers, dispatch, setOpenId)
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
  }, [dispatch])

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

  const toggleLayer = useCallback((id: string) => {
    setSelectedId(id)
    setOpenId((o) => (o === id ? null : id))
  }, [])
  const goToField = (fieldId: string, layerId: string = INPUT_CARD) => {
    // The field exists only once its card is unfolded.
    flushSync(() => setOpenId(layerId))
    const el = document.getElementById(fieldId)
    el?.focus()
    if (el instanceof HTMLInputElement) el.select()
    el?.closest('[data-layer-type]')?.scrollIntoView({ block: 'center' })
  }
  const goToLayer = (id: string) => {
    flushSync(() => {
      setPanel(true)
      setSelectedId(id)
      setOpenId(id)
    })
    document.getElementById(`layer-row-${id}`)?.scrollIntoView({ block: 'center' })
  }
  // After an explicit Calculate, unfold the first problem and bring it into view. Focus and caret stay where
  // they are: a card being edited is not folded under the user.
  const lastAttempt = useRef(state.attempt)
  useEffect(() => {
    if (state.attempt === lastAttempt.current) return
    lastAttempt.current = state.attempt
    const first = fieldErrors[0]
    const failed = first ? (first.layerId ?? INPUT_CARD) : state.committed?.result.errors[0]?.id
    if (!failed) return
    setPanel(true)
    const editing = document.activeElement?.closest('[data-testid="left-panel"] [data-card]')
    if (!editing) setOpenId(failed)
    requestAnimationFrame(() => {
      const target = (first && document.getElementById(first.fieldId)) ?? document.getElementById(`layer-row-${failed}`)
      target?.scrollIntoView({ block: 'center' })
    })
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
    <>
      <div className="flex h-screen flex-col overflow-hidden">
        <Topbar
          framework={state.draft.framework}
          theme={theme}
          dirty={dirty}
          modelName={state.draft.name}
          edited={edited}
          dispatch={dispatch}
          onToggleTheme={onToggleTheme}
          onHome={onHome}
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
        <div className={`grid min-h-0 flex-1 ${panel ? 'grid-cols-[18rem_minmax(0,1fr)]' : 'grid-cols-[minmax(0,1fr)]'}`}>
          <aside id="layer-panel" hidden={!panel} className="min-h-0 overflow-y-auto border-r-[1.5px] border-border bg-background" data-testid="left-panel">
            {fieldErrors.length > 0 && (
              <div role="alert" data-testid="parse-errors" className="sticky top-0 z-20 border-b-[1.5px] border-destructive bg-[color-mix(in_oklab,var(--destructive)_10%,var(--background))] px-3 py-2 text-destructive">
                <p className="font-medium">
                  Cannot calculate: {fieldErrors.length === 1 ? 'one field needs' : `${fieldErrors.length} fields need`} fixing. The table still shows the previous results.
                </p>
                <ul className="mt-0.5 max-h-28 overflow-y-auto">
                  {fieldErrors.map((e) => (
                    <li key={e.fieldId}>
                      <button type="button" className="text-left underline decoration-dotted underline-offset-2 hover:decoration-solid" data-testid={`error-link-${e.fieldId}`} onClick={() => goToField(e.fieldId, e.layerId)}>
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
            <InputEditor input={state.draft.input} firstLayerType={state.draft.layers[0]?.type} errors={state.errors.input} open={openId === INPUT_CARD} onToggle={() => setOpenId((o) => (o === INPUT_CARD ? null : INPUT_CARD))} dispatch={dispatch} />
            <LayerList
              layers={state.draft.layers}
              errors={state.errors.layers}
              results={results}
              stale={dirty}
              framework={state.draft.framework}
              keyBlocks={keyBlocks}
              selectedId={selectedId}
              openId={openId}
              onToggle={toggleLayer}
              actions={layerActions}
              dispatch={dispatch}
              onSelect={setSelectedId}
              undo={state.undo}
              inputRank={state.draft.input.length}
            />
          </aside>
          <main className="flex min-h-0 min-w-0 flex-col">
            <Tabs value={tab} onValueChange={(v) => setTab(v === 'table' ? 'table' : '3d')} className="min-h-0 flex-1 gap-0">
              <div className="flex items-center gap-3 px-3 py-2">
                <button type="button" className="btn-ghost -mr-1 size-7" aria-expanded={panel} aria-controls="layer-panel" aria-label={panel ? 'Hide the layers' : 'Show the layers'} title={panel ? 'Hide the layers' : 'Show the layers'} data-testid="panel-toggle" onClick={() => setPanel(!panel)}>
                  <PanelLeft className="size-4" />
                </button>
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
              {model && state.draft.layers.length > 0 && <KeyIdeaBar model={model} open={ideaOpen} onOpenChange={setIdeaOpen} />}
              <TabsContent value="table" className="results-panel min-h-0 overflow-x-hidden overflow-y-auto" data-testid="results-panel">
                <ResultsTable result={result} previous={state.committed?.previous} otherFramework={state.committed?.otherFramework} pendingLayers={dirty ? state.draft.layers.length : 0} dtype={state.dtype} keyBlocks={keyBlocks} moreColumns={moreColumns} selectedId={selectedId} onSelect={setSelectedId} onOpenInside={setInsideId} />
              </TabsContent>
              <TabsContent value="3d" className="relative min-h-0 overflow-hidden">
                {state.draft.layers.length === 0 && (
                  <div className="absolute inset-x-0 bottom-[16%] z-10 flex justify-center">
                    <button type="button" className="btn-primary h-10 px-5 font-hand text-[18px]" data-testid="add-first-layer" onClick={layerActions.openAdd}>Add your first layer</button>
                  </div>
                )}
                {result && (
                  <Suspense fallback={<p className="p-4 text-muted-foreground">Loading 3D view…</p>}>
                    <Network3D result={result} theme={theme} keyBlocks={keyBlocks} loss={model?.idea.loss} onOpenLoss={openLoss} lossOpen={ideaOpen} demo={exampleOpen ? demo : null} selectedId={selectedId} onSelect={setSelectedId} onOpenInside={setInsideId} />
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
    </>
  )
}
