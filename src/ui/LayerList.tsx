import { Fragment, memo, useMemo, useState, type Dispatch, type KeyboardEvent } from 'react'
import { ArrowDown, ArrowUp, Copy, Plus, Search, X } from 'lucide-react'
import { fmt, getLayerDef, listLayerDefs, parseParams, shapeStr, type Framework, type ParamValue, type LayerDef, type LayerResult } from '@/engine'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { CATEGORIES, CATEGORY_ORDER, categoryOf } from './categories'
import type { Action, DraftLayer } from './draft'

type VisibleFn = (params: Record<string, ParamValue>, ctx: { framework: Framework }) => boolean

/* ---------- one param field ---------- */

interface FieldProps {
  layerId: string
  def: LayerDef['params'][number]
  value: string | boolean | undefined
  error?: string
  dispatch: Dispatch<Action>
}

/** Defined at module level (never inside render) so inputs keep identity, focus and caret. */
const ParamField = memo(function ParamField({ layerId, def, value, error, dispatch }: FieldProps) {
  const id = `param-${layerId}-${def.key}`
  const set = (v: string | boolean) => dispatch({ type: 'setParam', id: layerId, key: def.key, value: v })
  const label = (
    <label htmlFor={id} className="mb-0.5 block text-[11px] leading-tight text-muted-foreground">
      {breakable(def.label)}
    </label>
  )
  let control
  if (def.kind === 'bool') {
    control = (
      <span className="flex h-[1.625rem] items-center">
        <input
          id={id}
          data-testid={id}
          type="checkbox"
          className="size-4 accent-primary"
          checked={value === true || value === 'true'}
          onChange={(e) => set(e.target.checked)}
        />
      </span>
    )
  } else if (def.kind === 'enum') {
    control = (
      <select id={id} data-testid={id} className="field w-full" value={String(value ?? def.default)} onChange={(e) => set(e.target.value)} aria-invalid={error ? true : undefined}>
        {def.options?.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    )
  } else {
    control = (
      <input
        id={id}
        data-testid={id}
        className={'field w-full'}
        value={typeof value === 'string' ? value : ''}
        autoComplete="off"
        spellCheck={false}
        aria-invalid={error ? true : undefined}
        title={error}
        onChange={(e) => set(e.target.value)}
      />
    )
  }
  const wrap = (
    <div className="flex min-w-0 flex-col">
      {def.help ? (
        <Tooltip>
          <TooltipTrigger render={<span className="block" />}>{label}</TooltipTrigger>
          <TooltipContent>{def.help}</TooltipContent>
        </Tooltip>
      ) : (
        label
      )}
      {control}
    </div>
  )
  return wrap
})

/** Lets long kwarg names (dim_feedforward) wrap after an underscore instead of being cut. */
function breakable(name: string) {
  const parts = name.split('_')
  return parts.map((p, i) => (
    <Fragment key={i}>
      {p}
      {i < parts.length - 1 && (
        <>
          _<wbr />
        </>
      )}
    </Fragment>
  ))
}

/* ---------- one layer row ---------- */

interface RowProps {
  layer: DraftLayer
  index: number
  count: number
  errors?: Record<string, string>
  res?: LayerResult
  stale: boolean
  selected: boolean
  framework: Framework
  dispatch: Dispatch<Action>
  onSelect: (id: string) => void
  onChangeType: (id: string) => void
}

const LayerRow = memo(function LayerRow({ layer, index, count, errors, res, stale, selected, framework, dispatch, onSelect }: RowProps) {
  const def = getLayerDef(layer.type)
  const cat = categoryOf(def?.category)
  const visibleDefs = useMemo(() => {
    if (!def) return []
    const parsed = parseParams(def, layer.params).params
    return def.params.filter((p) => !p.visible || (p.visible as VisibleFn)(parsed, { framework }))
  }, [def, layer.params, framework])

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!e.altKey || (e.key !== 'ArrowUp' && e.key !== 'ArrowDown')) return
    e.preventDefault()
    const target = e.target as HTMLElement
    dispatch({ type: 'moveLayer', id: layer.id, dir: e.key === 'ArrowUp' ? -1 : 1 })
    // DOM reorder can drop focus: restore it on the same element.
    requestAnimationFrame(() => {
      if (document.activeElement !== target) target.focus()
    })
  }

  const hasRes = res && res.input && res.output
  return (
    <div
      data-testid={`layer-row-${layer.id}`}
      data-layer-type={layer.type}
      onKeyDown={onKeyDown}
      onFocusCapture={() => onSelect(layer.id)}
      className={`sketch p-2 ${selected ? 'ring-2 ring-primary/50' : ''} ${res?.error && !stale ? 'border-destructive!' : ''}`}
      style={{ background: `color-mix(in oklab, ${cat.color} var(--tint), var(--card))` }}
    >
      <div className="flex items-center gap-1.5">
        <span
          title={cat.label}
          className="flex size-6 shrink-0 items-center justify-center rounded-[5px_7px_6px_8px] border-[1.5px] border-black/30 font-mono text-[11px] font-semibold tabular-nums text-[#1e1e1e]"
          style={{ background: cat.color }}
        >
          {index + 1}
        </span>
        <select
          aria-label={`Layer type ${index + 1}`}
          data-testid={`layer-type-${layer.id}`}
          className="field min-w-0 flex-1 font-medium"
          value={layer.type}
          onChange={(e) => dispatch({ type: 'changeType', id: layer.id, layerType: e.target.value })}
        >
          {!def && <option value={layer.type}>{layer.type} (unknown)</option>}
          <TypeOptions />
        </select>
        <div className="flex shrink-0 items-center">
          <IconBtn label="Duplicate" testid={`layer-dup-${layer.id}`} onClick={() => dispatch({ type: 'duplicateLayer', id: layer.id })}>
            <Copy className="size-3.5" />
          </IconBtn>
          <IconBtn label="Move up (Alt+↑)" testid={`layer-up-${layer.id}`} disabled={index === 0} onClick={() => dispatch({ type: 'moveLayer', id: layer.id, dir: -1 })}>
            <ArrowUp className="size-3.5" />
          </IconBtn>
          <IconBtn label="Move down (Alt+↓)" testid={`layer-down-${layer.id}`} disabled={index === count - 1} onClick={() => dispatch({ type: 'moveLayer', id: layer.id, dir: 1 })}>
            <ArrowDown className="size-3.5" />
          </IconBtn>
          <IconBtn label="Delete" testid={`layer-del-${layer.id}`} onClick={() => dispatch({ type: 'removeLayer', id: layer.id })}>
            <X className="size-3.5" />
          </IconBtn>
        </div>
      </div>
      {visibleDefs.length > 0 && (
        <div className="mt-2 grid grid-cols-4 items-end gap-x-2 gap-y-2">
          {visibleDefs.map((p) => (
            <ParamField key={p.key} layerId={layer.id} def={p} value={layer.params[p.key]} error={errors?.[p.key]} dispatch={dispatch} />
          ))}
        </div>
      )}
      <div
        data-testid={`layer-shape-${layer.id}`}
        title={stale && hasRes ? 'Result of the last Calculate: press Calculate to update it' : undefined}
        className={`mt-2 flex flex-wrap items-baseline justify-between gap-x-3 border-t border-dashed border-border pt-1.5 font-mono text-[11px] tabular-nums ${stale || !hasRes ? 'text-muted-foreground/60' : 'text-muted-foreground'}`}
      >
        {res?.error && !stale ? (
          <span className="text-destructive">{res.error}</span>
        ) : hasRes ? (
          <>
            <span>
              {shapeStr(res.input)} → <span className={stale ? '' : 'text-foreground'}>{shapeStr(res.output)}</span>
            </span>
            <span>{fmt(res.trainable)} params</span>
          </>
        ) : (
          <span className="font-sans italic">{res ? '—' : 'New layer: press Calculate to see its shapes'}</span>
        )}
      </div>
    </div>
  )
})

function IconBtn({ label, testid, onClick, disabled, children }: { label: string; testid: string; onClick: () => void; disabled?: boolean; children: React.ReactNode }) {
  return (
    <button type="button" aria-label={label} title={label} data-testid={testid} disabled={disabled} onClick={onClick} className="btn-ghost size-6 disabled:opacity-30">
      {children}
    </button>
  )
}

/** Static list of <optgroup>s built once from the registry. */
function TypeOptions() {
  const groups = useMemo(() => groupDefs(listLayerDefs()), [])
  return (
    <>
      {groups.map(([cat, defs]) => (
        <optgroup key={cat} label={categoryOf(cat).label}>
          {defs.map((d) => (
            <option key={d.type} value={d.type}>
              {d.type}
            </option>
          ))}
        </optgroup>
      ))}
    </>
  )
}

function groupDefs(defs: LayerDef[]): [string, LayerDef[]][] {
  const m = new Map<string, LayerDef[]>()
  for (const d of defs) m.set(d.category, [...(m.get(d.category) ?? []), d])
  const order = [...CATEGORY_ORDER, ...[...m.keys()].filter((k) => !CATEGORY_ORDER.includes(k))]
  return order.filter((k) => m.has(k)).map((k) => [k, m.get(k)!])
}

/* ---------- add-layer dialog ---------- */

function AddLayerDialog({ open, onOpenChange, onAdd }: { open: boolean; onOpenChange: (o: boolean) => void; onAdd: (type: string) => void }) {
  const [q, setQ] = useState('')
  const groups = useMemo(() => {
    const needle = q.trim().toLowerCase()
    const defs = listLayerDefs().filter((d) => !needle || `${d.type} ${d.label} ${d.description}`.toLowerCase().includes(needle))
    return groupDefs(defs)
  }, [q])
  const first = groups[0]?.[1][0]
  return (
    <Dialog open={open} onOpenChange={(o) => { onOpenChange(o); if (!o) setQ('') }}>
      <DialogContent className="max-w-md gap-2 p-3" data-testid="add-layer-dialog">
        <DialogHeader>
          <DialogTitle className="font-hand text-lg font-normal">Add a layer</DialogTitle>
        </DialogHeader>
        <div className="relative">
          <Search className="pointer-events-none absolute left-2 top-2 size-3.5 text-muted-foreground" />
          <input
            autoFocus
            data-testid="add-layer-search"
            className="field w-full pl-7"
            placeholder="Search (Conv, LSTM, Linear…)"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && first) {
                e.preventDefault()
                e.stopPropagation()
                onAdd(first.type)
              }
            }}
          />
        </div>
        <div className="max-h-[50vh] overflow-y-auto">
          {groups.length === 0 && <p className="p-2 text-muted-foreground">No layer found.</p>}
          {groups.map(([cat, defs]) => (
            <div key={cat} className="mb-1.5">
              <div className="sticky top-0 bg-popover py-0.5 font-hand text-[13px] text-muted-foreground">
                <span className="mr-1.5 inline-block size-2.5 rounded-sm border border-black/30 align-middle" style={{ background: categoryOf(cat).color }} />
                {categoryOf(cat).label}
              </div>
              {defs.map((d) => (
                <button key={d.type} type="button" data-testid={`add-${d.type}`} onClick={() => onAdd(d.type)} className="flex w-full items-baseline gap-2 rounded px-1.5 py-1 text-left hover:bg-accent focus-visible:bg-accent focus-visible:outline-none">
                  <span className="font-mono text-[12px] font-medium">{d.type}</span>
                  <span className="truncate text-[11px] text-muted-foreground">{d.description}</span>
                </button>
              ))}
            </div>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  )
}

/* ---------- list ---------- */

interface ListProps {
  layers: DraftLayer[]
  errors: Record<string, Record<string, string>>
  results: Map<string, LayerResult>
  stale: boolean
  framework: Framework
  selectedId: string | null
  dispatch: Dispatch<Action>
  onSelect: (id: string) => void
  canUndo: boolean
}

export function LayerList({ layers, errors, results, stale, framework, selectedId, dispatch, onSelect, canUndo }: ListProps) {
  const [adding, setAdding] = useState(false)
  return (
    <section className="p-3" data-testid="layer-list">
      <div className="mb-2 flex items-baseline justify-between">
        <h2 className="font-hand text-[17px] leading-none">Layers</h2>
        <div className="flex items-baseline gap-3 text-[11px] text-muted-foreground">
          <span data-testid="layer-count">
            {layers.length} layer{layers.length === 1 ? '' : 's'}
          </span>
          <button
            type="button"
            data-testid="reset-architecture"
            title="Restore the architecture as it was loaded (preset or import)"
            className="underline decoration-dotted underline-offset-2 hover:text-foreground"
            onClick={() => dispatch({ type: 'reset' })}
          >
            Reset
          </button>
          <button
            type="button"
            data-testid="clear-layers"
            title="Remove every layer (keeps the input tensor)"
            className="underline decoration-dotted underline-offset-2 hover:text-foreground"
            onClick={() => dispatch({ type: 'clearLayers' })}
          >
            Clear
          </button>
          {canUndo && (
            <button
              type="button"
              data-testid="undo-reset"
              title="Bring back the layers as they were before Reset / Clear"
              className="font-medium text-primary underline decoration-dotted underline-offset-2"
              onClick={() => dispatch({ type: 'undoReset' })}
            >
              Undo
            </button>
          )}
        </div>
      </div>
      {layers.length === 0 && (
        <p className="sketch border-dashed px-3 py-4 text-center text-muted-foreground shadow-none" data-testid="layers-empty">
          No layers yet. Add one below, or start from an example in <strong className="font-medium text-foreground">Presets</strong>.
        </p>
      )}
      <div className="flex flex-col gap-2">
        {layers.map((l, i) => (
          <LayerRow
            key={l.id}
            layer={l}
            index={i}
            count={layers.length}
            errors={errors[l.id]}
            res={results.get(l.id)}
            stale={stale}
            selected={selectedId === l.id}
            framework={framework}
            dispatch={dispatch}
            onSelect={onSelect}
            onChangeType={onSelect}
          />
        ))}
      </div>
      <button type="button" data-testid="add-layer" onClick={() => setAdding(true)} className="btn mt-2 h-8 w-full justify-center border-dashed">
        <Plus className="size-3.5" /> Add a layer
      </button>
      <AddLayerDialog
        open={adding}
        onOpenChange={setAdding}
        onAdd={(type) => {
          dispatch({ type: 'addLayer', layerType: type })
          setAdding(false)
        }}
      />
    </section>
  )
}

export { CATEGORIES }
