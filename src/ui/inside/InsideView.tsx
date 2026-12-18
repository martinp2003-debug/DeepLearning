import { type LayerResult, type DType, shapeStr, fmt } from '@/engine'
import type { Theme } from '../theme'
import { useRef, useState } from 'react'
import { Dialog, DialogContent, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { useInsideNavigation } from './inside-view/useInsideNavigation'
import { ROLES, roleOfNode, type Role } from '../palette'
import { fillFor } from './kinds'
import { drawnRoles } from './layout3d/parts'
import { hasConditioning } from './diffusion'
import { InsideDiagram } from './inside-view/InsideDiagram'
import { UnrolledPanel } from './inside-view/RecurrentDetails'
import { NodePanel, GraphPanel, Facts, nonTrainableLabel } from './inside-view/GraphDetails'

export { RichLabel } from './inside-view/RichLabel'

interface Props {
  layer: LayerResult | null
  dtype: DType
  theme: Theme
  onClose: () => void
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

function InsideBody({ layer, dtype, theme }: { layer: LayerResult; dtype: DType; theme: Theme }) {
  const internals = layer.internals!
  const [mode, setMode] = useState<'3d' | '2d'>('3d')
  const navigation = useInsideNavigation(layer.type, internals)
  const { view, setView, graphIdx, setGraphIdx, path, uLayer, setULayer, conditioning, setConditioning,
    top, fullGraph, diffusion, graph, unrolled, clear, open, goTo, focus } = navigation
  const def = layer.type
  // In 3D, a glass box also shows the colours of its content.
  const used = new Set(mode === '3d' ? graph.nodes.flatMap((n) => drawnRoles(n, graph)) : graph.nodes.map(roleOfNode))
  const roles = (Object.keys(ROLES) as Role[]).filter((r) => used.has(r))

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
          <InsideDiagram mode={mode} theme={theme} navigation={navigation} onUnsupported={() => setMode('2d')} />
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
                    {roles.map((role) => (
                      <li key={role} className="flex items-center gap-1">
                        <span className="inline-block size-3 rounded-[3px] border border-foreground/40" style={{ background: mode === '3d' ? ROLES[role].color : fillFor(role) }} />
                        {ROLES[role].name}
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
