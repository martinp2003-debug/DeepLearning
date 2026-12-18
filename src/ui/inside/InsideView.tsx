import { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react'
import {
  BYTES_PER_ELEMENT,
  DTYPE_LABEL,
  bytesFor,
  fmt,
  formatBytes,
  shapeStr,
  type DType,
  type InternalGraph,
  type InternalNode,
  type LayerResult,
  type UnrolledRecurrent,
} from '@/engine'
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { Tex } from '../Tex'
import { GraphDiagram } from './GraphDiagram'
import { diffusionGraph, hasConditioning } from './diffusion'
import { KIND_STYLE, NO_PARAMS, fillFor } from './kinds'
import { bestLayout, fitScale, layoutUnrolled, shapesText } from './layout'
import { layoutDiffusion2D, padLayout } from './layout-diffusion'
import { layoutVision2D } from './layout-vision'
import { graphSplit, isBufferName, nodeSplit, splitText } from './paramSplit'
import { subscriptRuns } from './text'
import { UnrolledDiagram } from './UnrolledDiagram'
import type { Theme } from '../theme'

// Three.js is only downloaded when the dialog opens.
const Inside3D = lazy(() => import('./Inside3D'))

interface Props {
  layer: LayerResult | null
  dtype: DType
  theme: Theme
  onClose: () => void
}

/** What the non-trainable count of a layer is made of: buffers (BatchNorm statistics), frozen weights, or both. */
function nonTrainableLabel(layer: LayerResult): string {
  const s = layer.internals ? layer.internals.graphs.reduce((a, g) => ({ buffers: a.buffers + graphSplit(g).buffers, frozen: a.frozen + graphSplit(g).frozen }), { buffers: 0, frozen: 0 }) : { buffers: 0, frozen: 0 }
  if (s.frozen > 0 && s.buffers === 0) return 'non-trainable (frozen weights)'
  if (s.buffers > 0 && s.frozen === 0) return 'non-trainable (buffers)'
  return 'non-trainable'
}

/** Large dialog showing what happens inside a composite layer. Esc closes (Base UI dialog). */
export function InsideView({ layer, dtype, theme, onClose }: Props) {
  // Focus the dialog itself on open, not the first diagram node (focusing a node selects it).
  const initial = useRef<HTMLElement | null>(null)
  return (
    <Dialog open={!!layer?.internals} onOpenChange={(o) => !o && onClose()}>
      <DialogContent
        ref={(el: HTMLDivElement | null) => {
          initial.current = el
        }}
        tabIndex={-1}
        className="flex h-[min(92vh,1040px)] w-[min(96vw,1800px)] max-w-none flex-col gap-0 overflow-hidden p-0 sm:max-w-none"
        data-testid="inside-view"
        initialFocus={initial}
      >
        {layer?.internals && <InsideBody key={layer.id} layer={layer} dtype={dtype} theme={theme} />}
      </DialogContent>
    </Dialog>
  )
}

/** Two-way switch of the dialog header. */
function Choice<T extends string>({ label, value, options, onChange, testid }: { label: string; value: T; options: [T, string][]; onChange: (v: T) => void; testid: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="flex overflow-hidden rounded-[6px_8px_7px_9px] border-[1.5px] border-border">
      {options.map(([v, text]) => (
        <button
          key={v}
          type="button"
          role="radio"
          aria-checked={value === v}
          data-testid={`${testid}-${v}`}
          onClick={() => onChange(v)}
          className={`px-2.5 py-0.5 font-hand text-[14px] ${value === v ? 'bg-primary text-primary-foreground' : 'hover:bg-accent'}`}
        >
          {text}
        </button>
      ))}
    </div>
  )
}

/** "h_{t-1}" → h<sub>t-1</sub>, "h_t^(0)" → h<sub>t</sub><sup>(0)</sup> */
export function RichLabel({ label }: { label: string }) {
  return (
    <>
      {subscriptRuns(label).map((r, i) =>
        r.sub ? <sub key={i}>{r.text}</sub> : r.sup ? <sup key={i}>{r.text}</sup> : <span key={i}>{r.text}</span>,
      )}
    </>
  )
}

function InsideBody({ layer, dtype, theme }: { layer: LayerResult; dtype: DType; theme: Theme }) {
  const internals = layer.internals!
  const [view, setView] = useState<'cell' | 'unrolled'>('cell')
  const [mode, setMode] = useState<'3d' | '2d'>('3d')
  const [graphIdx, setGraphIdx] = useState(0)
  const [path, setPath] = useState<InternalNode[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [hovered, setHovered] = useState<string | null>(null)
  const [uLayer, setULayer] = useState<number | null>(null)
  const [conditioning, setConditioning] = useState(false)

  const top = internals.graphs[graphIdx] ?? internals.graphs[0]
  const fullGraph = path.length ? path[path.length - 1].detail! : top
  const diffusion = layer.type === 'UNet2D' || layer.type === 'ControlNet'
  const graph = useMemo(() => diffusion ? diffusionGraph(fullGraph, conditioning) : fullGraph, [conditioning, diffusion, fullGraph])
  const unrolled = view === 'unrolled' ? internals.unrolled : undefined

  // `hovered` is sticky: the last block the pointer passed over stays in the details panel, so the
  // user can move to the panel (scroll, "Open …") without clicking the block first.
  // Only these reset it: clear(), open(), goTo(), layer picker, conditioning toggle, background click.
  const clear = () => {
    setSelected(null)
    setHovered(null)
  }
  const hover = (id: string | null) => {
    if (id !== null) setHovered(id) // leaving a block (null) keeps the last one
  }
  const pick = (id: string) => {
    setSelected(id)
    setHovered(id)
  }
  const open = (n: InternalNode) => {
    if (!n.detail) return
    setPath((p) => [...p, n])
    clear()
  }
  const goTo = (depth: number) => {
    setPath((p) => p.slice(0, depth))
    clear()
  }

  // Fit the diagram to the available space (never below 55 % or above 125 %).
  const host = useRef<HTMLDivElement>(null)
  const [box, setBox] = useState({ w: 900, h: 500 })
  useEffect(() => {
    const el = host.current
    if (!el) return
    const ro = new ResizeObserver(() => setBox({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const size = useMemo(() => {
    if (unrolled) {
      const l = layoutUnrolled(unrolled)
      return { w: l.width, h: l.height, layout: undefined }
    }
    const l = layoutVision2D(graph) ?? layoutDiffusion2D(graph) ?? padLayout(bestLayout(graph, box.w - 24, box.h - 24), graph)
    return { w: l.width, h: l.height, layout: l }
  }, [graph, unrolled, box])
  const scale = fitScale({ width: size.w, height: size.h }, box.w - 24, box.h - 24)

  const focusId = hovered ?? selected
  const focus = focusId ? graph.nodes.find((n) => n.id === focusId) ?? null : null
  // The highlight follows the node shown in the panel.
  const shownId = focus?.id ?? null
  const accentId = !unrolled && path.length === 0 && internals.graphs.length > 1 && graphIdx > 0 ? 'ih' : undefined
  const def = layer.type
  const kinds = [...new Map(graph.nodes.map((n) => [KIND_STYLE[n.kind].name, n.kind])).entries()]

  return (
    <>
      <header className="flex flex-wrap items-baseline gap-x-4 gap-y-1 border-b-[1.5px] border-border px-4 py-2.5 pr-12">
        <DialogTitle className="font-hand text-[22px] leading-none font-normal">
          Inside {def} <span className="text-muted-foreground">· row #{layer.index + 1}</span>
        </DialogTitle>
        <DialogDescription className="font-mono text-[12px] tabular-nums text-muted-foreground">
          in {shapeStr(layer.input)} → out <strong className="text-foreground">{shapeStr(layer.output)}</strong> · <span data-testid="inside-header-params">{fmt(layer.trainable)} trainable{layer.nonTrainable > 0 && <> + {fmt(layer.nonTrainable)} {nonTrainableLabel(layer)}</>}</span>
        </DialogDescription>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          {internals.unrolled && (
            <Choice label="View" value={view} onChange={setView} options={[['cell', 'One cell'], ['unrolled', 'Unrolled']]} testid="inside-view" />
          )}
          <Choice label="Drawing" value={mode} onChange={setMode} options={[['3d', '3D'], ['2d', '2D']]} testid="inside-mode" />
        </div>
      </header>

      {!unrolled && (
        <nav className="flex flex-wrap items-center gap-x-2 gap-y-1 border-b border-dashed border-border px-4 py-1.5 text-[12px]" aria-label="Diagram">
          {internals.graphs.length > 1 && path.length === 0 && (
            <span className="mr-2 flex items-center gap-1" role="radiogroup" aria-label="Stacked layer">
              {internals.graphs.map((g, i) => {
                const inSize = internals.unrolled?.layers[i]?.inputSize
                return (
                  <button
                    key={g.id}
                    type="button"
                    role="radio"
                    aria-checked={i === graphIdx}
                    data-testid={`inside-graph-pick-${i}`}
                    className={`btn h-6 ${i === graphIdx ? 'border-primary bg-accent' : ''}`}
                    onClick={() => {
                      setGraphIdx(i)
                      clear()
                    }}
                  >
                    Layer {i}
                    {inSize !== undefined && <span className="font-mono text-[11px] tabular-nums text-muted-foreground"> · in {fmt(inSize)}</span>}
                  </button>
                )
              })}
            </span>
          )}
          <ol className="flex items-center gap-1 font-hand text-[15px]" data-testid="inside-breadcrumb">
            {[top, ...path.map((p) => p.detail!)].map((g, i, all) => (
              <li key={i} className="flex items-center gap-1">
                {i > 0 && <span className="text-muted-foreground">›</span>}
                {i < all.length - 1 ? (
                  <button type="button" className="underline decoration-dashed underline-offset-4 hover:text-primary" onClick={() => goTo(i)}>
                    {g.title}
                  </button>
                ) : (
                  <span>{g.title}</span>
                )}
              </li>
            ))}
          </ol>
          {path.length === 0 && top.repeatLabel && (
            <span className="rounded-[4px_6px_5px_7px] border border-dashed border-primary px-1.5 font-hand text-[14px] text-primary" data-testid="inside-repeat">
              {top.repeatLabel}
            </span>
          )}
          {diffusion && hasConditioning(fullGraph) && (
            <label className="ml-auto flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={conditioning}
                onChange={(e) => {
                  setConditioning(e.target.checked)
                  clear()
                }}
              />
              Show conditioning
            </label>
          )}
          {path.length > 0 && (
            <button type="button" className={`btn h-6 ${diffusion && hasConditioning(fullGraph) ? '' : 'ml-auto'}`} onClick={() => goTo(path.length - 1)} data-testid="inside-back">
              ← Back
            </button>
          )}
        </nav>
      )}

      <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_clamp(240px,22vw,330px)]">
        <div className="flex min-h-0 min-w-0 flex-col">
          <div ref={host} className={`min-h-0 flex-1 ${mode === '3d' ? 'overflow-hidden' : 'overflow-auto p-3'}`} data-testid="inside-canvas">
            {mode === '3d' ? (
              <Suspense fallback={<p className="p-4 text-muted-foreground">Loading 3D view…</p>}>
                <Inside3D
                  graph={graph}
                  unrolled={unrolled}
                  theme={theme}
                  selectedId={selected}
                  stickyId={shownId}
                  accentId={accentId}
                  selectedLayer={uLayer}
                  onSelect={pick}
                  onHover={hover}
                  onBackground={clear}
                  onOpen={open}
                  onSelectLayer={setULayer}
                  onUnsupported={() => setMode('2d')}
                />
              </Suspense>
            ) : unrolled ? (
              <UnrolledDiagram info={unrolled} scale={scale} selectedLayer={uLayer} onSelectLayer={setULayer} />
            ) : (
              <GraphDiagram graph={graph} layout={size.layout} scale={scale} selectedId={selected} accentId={accentId} onSelect={pick} onHover={hover} onBackground={clear} onOpen={open} />
            )}
          </div>
        </div>
        <aside className="min-h-0 overflow-y-auto border-l-[1.5px] border-border bg-muted/30 p-3" data-testid="inside-details" aria-live="polite">
          {unrolled && uLayer !== null ? (
            <UnrolledPanel info={unrolled} selected={uLayer} onSelect={setULayer} />
          ) : !unrolled && focus ? (
            <NodePanel node={focus} onOpen={open} onBack={clear} />
          ) : (
            <details key={unrolled ? 'unrolled' : graph.id} open>
              <summary className="cursor-pointer text-[13px] font-medium" data-testid="inside-diagram-details">Diagram details</summary>
              <div className="mt-3 space-y-3">
                {unrolled
                  ? <UnrolledPanel info={unrolled} selected={uLayer} onSelect={setULayer} />
                  : <GraphPanel graph={fullGraph} layer={layer} showLayerTotal={path.length === 0 && internals.graphs.length > 1} mode3d={mode === '3d'} />}
                <p className="text-[12.5px] text-muted-foreground" data-testid="inside-select-hint">
                  {unrolled ? 'Select a layer to see its weights and how many it has.' : 'Select a block to inspect its formula and tensors. Blocks marked “open” contain a diagram of their own: double-click or press Enter to see how they work.'}
                </p>
                {!unrolled && (
                  <>
                  <Facts graph={graph} dtype={dtype} />
                  <ul className="flex flex-wrap gap-x-3 gap-y-1 border-t border-dashed border-border pt-2 text-[11px] text-muted-foreground" aria-label="Legend">
                    {kinds.map(([name, kind]) => (
                      <li key={name} className="flex items-center gap-1">
                        <span className="inline-block size-3 rounded-[3px] border border-foreground/40" style={{ background: mode === '3d' ? KIND_STYLE[kind].color : fillFor(kind) }} />
                        {name}
                      </li>
                    ))}
                    {graph.edges.some((e) => e.kind === 'state') && (<li className="flex items-center gap-1">
                      <svg width="22" height="6" aria-hidden><path d="M1 3H21" stroke="var(--muted-foreground)" strokeDasharray="5 4" strokeWidth="1.4" /></svg>
                      Recurrent state
                    </li>)}
                    {graph.edges.some((e) => e.kind === 'residual') && (<li className="flex items-center gap-1">
                      <svg width="22" height="6" aria-hidden><path d="M1 3H21" stroke="var(--inside-residual)" strokeDasharray={mode === '3d' ? undefined : '9 4'} strokeWidth="1.4" /></svg>
                      Skip connection
                    </li>)}
                  </ul>
                  </>
                )}
              </div>
            </details>
          )}
        </aside>
      </div>
    </>
  )
}

function Facts({ graph, dtype }: { graph: InternalGraph; dtype: DType }) {
  const a = graph.attention
  if (!graph.facts?.length && !a) return null
  return (
    <div className="space-y-3 text-[12px] leading-snug" data-testid="inside-facts">
      {graph.facts?.map((f) => (
        <div key={f.label} className="space-y-0.5">
          <p className="font-medium">{f.label}</p>
          <div className="overflow-x-auto"><Tex tex={f.tex} /></div>
          {f.note && <p className="text-muted-foreground"><RichLabel label={f.note} /></p>}
        </div>
      ))}
      {a && (
        <div className="space-y-0.5" data-testid="inside-attention-size">
          <p className="font-medium">Scores {shapeStr(a.scoreShape)}</p>
          <p className="font-mono tabular-nums">
            {fmt(a.scoreElements)} elements · {formatBytes(bytesFor(a.scoreElements, dtype))} in {DTYPE_LABEL[dtype]} ({BYTES_PER_ELEMENT[dtype]} B each)
          </p>
          <p className="text-muted-foreground">
            {a.cross
              ? 'There is one score per pair (query, key), so doubling one of the two lengths doubles this size.'
              : 'There is one score per pair of positions, so doubling the length multiplies this size by 4.'}
          </p>
        </div>
      )}
      {a && (
        <p className="text-muted-foreground" data-testid="inside-attention-symbols">
          N = batch size · h = heads · L = {fmt(a.queryLength)} query positions · S = {fmt(a.keyLength)} key positions{a.cross ? '' : ' (same sequence, so S = L)'} · E = {fmt(a.embed)} features · <RichLabel label="d_k" /> = E / h = features per head
        </p>
      )}
    </div>
  )
}

function ParamTable({ params }: { params: InternalNode['params'] }) {
  return (
    <table className="w-full font-mono text-[11.5px] tabular-nums">
      <thead>
        <tr className="text-left text-muted-foreground">
          <th className="border-b border-border pb-0.5 font-normal">tensor</th>
          <th className="border-b border-border pb-0.5 font-normal">shape</th>
          <th className="border-b border-border pb-0.5 text-right font-normal">count</th>
        </tr>
      </thead>
      <tbody>
        {params.map((p, i) => (
          <tr key={i} className="align-top">
            <td className="pr-2 break-all">
              {p.name}
              {isBufferName(p.name) && <span className="text-muted-foreground"> (buffer)</span>}
              {p.slice && <span className="text-muted-foreground">{p.slice}</span>}
            </td>
            <td className="pr-2 whitespace-nowrap">{shapeStr(p.shape)}</td>
            <td className="text-right">{fmt(p.count)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function NodePanel({ node, onOpen, onBack }: { node: InternalNode; onOpen: (n: InternalNode) => void; onBack: () => void }) {
  const split = nodeSplit(node)
  const total = split.trainable + split.frozen + split.buffers
  return (
    <div className="space-y-3" data-testid="inside-node-details">
      <button type="button" className="text-[11.5px] text-muted-foreground underline decoration-dashed underline-offset-4 hover:text-primary" onClick={onBack} data-testid="inside-back-to-diagram">
        ← Diagram details
      </button>
      <div>
        <h3 className="font-hand text-[19px] leading-tight">
          <RichLabel label={node.label} />
        </h3>
        <p className="text-[11px] text-muted-foreground">{KIND_STYLE[node.kind].name}</p>
      </div>
      <div>
        <p className="text-[11px] text-muted-foreground">Output shape</p>
        <p className="font-mono text-[13px] tabular-nums" data-testid="inside-node-shape">{shapesText(node.shapes)}</p>
      </div>
      {node.formula && (
        <div className="overflow-x-auto text-[14px]">
          <Tex tex={node.formula} display />
        </div>
      )}
      {node.note && <p className="text-[12.5px] leading-snug"><RichLabel label={node.note} /></p>}
      {node.params.length > 0 && (
        <div>
          <p className="mb-1 text-[11px] text-muted-foreground">Parameters owned</p>
          <ParamTable params={node.params} />
        </div>
      )}
      {total > 0 && (
        <p className="font-mono text-[12px] tabular-nums">
          Parameters θ = <strong>{splitText(split, 'trainable')}</strong>
          {node.detail && <span className="text-muted-foreground"> (inside the block)</span>}
        </p>
      )}
      {total === 0 && !node.detail && <p className="text-[12px] text-muted-foreground">{NO_PARAMS[node.kind] ?? 'Nothing to learn in this step: it has no parameters.'}</p>}
      {node.detail && (
        <button type="button" className="btn-primary" onClick={() => onOpen(node)} data-testid="inside-open-block">
          Open {node.label} ↗
        </button>
      )}
    </div>
  )
}

/** `showLayerTotal`: only with several diagrams. With a single one, its own total (copies included) is already the layer total. */
function GraphPanel({ graph, showLayerTotal, layer, mode3d }: { graph: InternalGraph; showLayerTotal: boolean; layer: LayerResult; mode3d: boolean }) {
  const one = graphSplit({ ...graph, repeat: 1 })
  return (
    <div className="space-y-3 text-[12.5px]">
      {graph.subtitle && <p><RichLabel label={graph.subtitle} /></p>}
      <div className="font-mono text-[12px] tabular-nums" data-testid="inside-param-sum">
        <p>
          Parameters (θ) in this diagram: <strong>{splitText(one, 'trainable') ?? '0'}</strong>
        </p>
        {graph.repeat > 1 && (
          <p>
            × {graph.repeat} copies = <strong>{splitText(graphSplit(graph), 'trainable')}</strong>
          </p>
        )}
        {showLayerTotal && (
          <p className="text-muted-foreground">
            Whole layer, all diagrams: {fmt(layer.trainable)} trainable{layer.nonTrainable > 0 && <> + {fmt(layer.nonTrainable)} {nonTrainableLabel(layer)}</>}
          </p>
        )}
      </div>
      {mode3d && <p className="text-muted-foreground">Drag to turn the view, scroll to zoom, right-drag to move it.</p>}
    </div>
  )
}

function UnrolledPanel({ info, selected, onSelect }: { info: UnrolledRecurrent; selected: number | null; onSelect: (l: number) => void }) {
  const sel = selected !== null ? info.layers[selected] : null
  const D = info.directions
  const all = info.layers.reduce((a, l) => a + l.directions.reduce((b, d) => b + d.total, 0), 0)
  return (
    <div className="space-y-3 text-[12.5px]" data-testid="inside-unrolled-panel">
      <p className="text-muted-foreground">
        The same cell is applied at every time step with the <strong className="text-foreground">same weights</strong>. Each layer{D === 2 ? ' and each direction' : ''} has its own weights. Click a cell for its tensors.
      </p>
      <table className="w-full font-mono text-[11.5px] tabular-nums">
        <thead>
          <tr className="text-left text-muted-foreground">
            <th className="border-b border-border font-normal">layer</th>
            <th className="border-b border-border font-normal">
              I<sub>l</sub>
            </th>
            <th className="border-b border-border text-right font-normal">θ / dir</th>
            <th className="border-b border-border text-right font-normal">× D</th>
          </tr>
        </thead>
        <tbody>
          {info.layers.map((l) => (
            <tr key={l.index} className={`cursor-pointer ${selected === l.index ? 'bg-primary/12' : 'hover:bg-accent'}`} onClick={() => onSelect(l.index)}>
              <td>{l.index}</td>
              <td>{fmt(l.inputSize)}</td>
              <td className="text-right">{fmt(l.directions[0].total)}</td>
              <td className="text-right">{fmt(l.directions.reduce((a, d) => a + d.total, 0))}</td>
            </tr>
          ))}
          <tr className="font-semibold">
            <td colSpan={3}>total</td>
            <td className="text-right">{fmt(all)}</td>
          </tr>
        </tbody>
      </table>
      {sel && (
        <div className="space-y-2">
          <p className="font-hand text-[16px]">Layer {sel.index} tensors</p>
          {sel.directions.map((d) => (
            <div key={d.dir}>
              {D === 2 && <p className="text-[11px] text-muted-foreground">{d.dir}</p>}
              <ParamTable params={d.params} />
            </div>
          ))}
        </div>
      )}
      <div className="space-y-1 border-t border-dashed border-border pt-2">
        <p className="font-hand text-[16px]">Output {shapeStr(info.output)}</p>
        <div className="overflow-x-auto">
          <Tex tex={info.outputFormula} />
        </div>
        <p>{info.outputNote}</p>
      </div>
    </div>
  )
}
