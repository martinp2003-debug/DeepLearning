import { Fragment, memo, useCallback, useEffect, useMemo, useRef, useState, type Dispatch, type KeyboardEvent } from 'react'
import { ArrowDown, ArrowUp, Copy, Plus, Search, TriangleAlert, X } from 'lucide-react'
import { fmt, getLayerDef, listLayerDefs, parseParams, shapeStr, type Framework, type ParamValue, type LayerDef, type LayerResult } from '@/engine'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { CATEGORIES, CATEGORY_ORDER, categoryKey, categoryOf } from './categories'
import { newId, type Action, type DraftLayer, type UndoPoint } from './draft'
import { helpFor } from './glossary'
import { guessRank, searchLayers } from './layerSearch'
import { shownWarnings } from './warnings'

type VisibleFn = (params: Record<string, ParamValue>, ctx: { framework: Framework }) => boolean

/* ---------- one param field ---------- */

interface FieldProps {
  layerId: string
  layerType: string
  def: LayerDef['params'][number]
  value: string | boolean | undefined
  error?: string
  dispatch: Dispatch<Action>
}

/** Defined at module level (never inside render) so inputs keep identity, focus and caret. */
const ParamField = memo(function ParamField({ layerId, layerType, def, value, error, dispatch }: FieldProps) {
  const id = `param-${layerId}-${def.key}`
  const set = (v: string | boolean) => dispatch({ type: 'setParam', id: layerId, key: def.key, value: v })
  const help = helpFor(layerType, def)
  const label = (
    <label htmlFor={id} className={`mb-0.5 block w-fit text-[11px] leading-tight text-muted-foreground ${help ? 'cursor-help underline decoration-border decoration-dotted underline-offset-2' : ''}`}>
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
          aria-description={help}
          className="size-4 accent-primary"
          checked={value === true || value === 'true'}
          onChange={(e) => set(e.target.checked)}
        />
      </span>
    )
  } else if (def.kind === 'enum') {
    control = (
      <select id={id} data-testid={id} aria-description={help} className="field w-full" value={String(value ?? def.default)} onChange={(e) => set(e.target.value)} aria-invalid={error ? true : undefined}>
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
        className="field w-full"
        aria-description={help}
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
      {help ? (
        <Tooltip>
          <TooltipTrigger render={<span className="block" />}>{label}</TooltipTrigger>
          <TooltipContent>{help}</TooltipContent>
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
  /** Position of the layer that stopped the last calculation, when it is before this one. */
  blockedBy?: number
  /** Non-blocking notes of the last calculation (e.g. Linear without Flatten). */
  warnings: string[]
  stale: boolean
  selected: boolean
  framework: Framework
  dispatch: Dispatch<Action>
  onSelect: (id: string) => void
  onDuplicate: (id: string) => void
  onRemove: (id: string) => void
}

const LayerRow = memo(function LayerRow({ layer, index, count, errors, res, blockedBy, warnings, stale, selected, framework, dispatch, onSelect, onDuplicate, onRemove }: RowProps) {
  const def = getLayerDef(layer.type)
  const cat = categoryOf(layer.type)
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
  const fieldErrors = Object.values(errors ?? {})
  return (
    <div
      data-testid={`layer-row-${layer.id}`}
      data-layer-type={layer.type}
      onKeyDown={onKeyDown}
      onFocusCapture={() => onSelect(layer.id)}
      className={`sketch scroll-my-3 p-2 ${selected ? 'ring-2 ring-primary/50' : ''} ${fieldErrors.length > 0 || (res?.error && !stale) ? 'border-destructive!' : ''}`}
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
          <IconBtn label="Duplicate" testid={`layer-dup-${layer.id}`} onClick={() => onDuplicate(layer.id)}>
            <Copy className="size-3.5" />
          </IconBtn>
          <IconBtn label="Move up (Alt+↑)" testid={`layer-up-${layer.id}`} disabled={index === 0} onClick={() => dispatch({ type: 'moveLayer', id: layer.id, dir: -1 })}>
            <ArrowUp className="size-3.5" />
          </IconBtn>
          <IconBtn label="Move down (Alt+↓)" testid={`layer-down-${layer.id}`} disabled={index === count - 1} onClick={() => dispatch({ type: 'moveLayer', id: layer.id, dir: 1 })}>
            <ArrowDown className="size-3.5" />
          </IconBtn>
          <IconBtn label="Delete" testid={`layer-del-${layer.id}`} onClick={() => onRemove(layer.id)}>
            <X className="size-3.5" />
          </IconBtn>
        </div>
      </div>
      {visibleDefs.length > 0 && (
        <div className="mt-2 grid grid-cols-4 items-end gap-x-2 gap-y-2">
          {visibleDefs.map((p) => (
            <ParamField key={p.key} layerId={layer.id} layerType={layer.type} def={p} value={layer.params[p.key]} error={errors?.[p.key]} dispatch={dispatch} />
          ))}
        </div>
      )}
      <div
        data-testid={`layer-shape-${layer.id}`}
        title={stale && hasRes ? 'Result of the last Calculate: press Calculate to update it' : undefined}
        className={`mt-2 flex flex-wrap items-baseline justify-between gap-x-3 border-t border-dashed border-border pt-1.5 font-mono text-[11px] tabular-nums text-muted-foreground`}
      >
        {fieldErrors.length > 0 ? (
          <ul className="font-sans text-[12px] text-destructive" data-testid={`layer-errors-${layer.id}`}>
            {fieldErrors.map((m) => (
              <li key={m}>{m}</li>
            ))}
          </ul>
        ) : res?.error && !stale ? (
          <span className="font-sans text-[12px] text-destructive">{res.error}</span>
        ) : hasRes ? (
          <>
            <span>
              {shapeStr(res.input)} → <span className={stale ? '' : 'text-foreground'}>{shapeStr(res.output)}</span>
            </span>
            <span>{fmt(res.trainable)} params</span>
          </>
        ) : (
          <span className="font-sans italic">{!res || stale ? 'Not calculated yet: press Calculate' : blockedBy ? `Waiting for layer ${blockedBy} to be fixed` : '—'}</span>
        )}
      </div>
      {!stale &&
        warnings.map((w) => (
          <p key={w} data-testid={`layer-warning-${layer.id}`} className="mt-1.5 flex gap-1.5 text-[12px] leading-snug text-amber-800 dark:text-amber-200">
            <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden /> {w}
          </p>
        ))}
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
        <optgroup key={cat} label={CATEGORIES[cat]?.label ?? 'Other'}>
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
  for (const d of defs) m.set(categoryKey(d.type), [...(m.get(categoryKey(d.type)) ?? []), d])
  const order = [...CATEGORY_ORDER, ...[...m.keys()].filter((k) => !CATEGORY_ORDER.includes(k))]
  return order.filter((k) => m.has(k)).map((k) => [k, m.get(k)!])
}

/* ---------- add-layer dialog ---------- */

interface AddProps {
  open: boolean
  onOpenChange: (o: boolean) => void
  onAdd: (type: string) => void
  /** Rank of the tensor the new layer will receive: orders the suggestions. */
  rank: number
  /** Element focused once the dialog is closed. */
  finalFocus: () => HTMLElement | null
}

function AddLayerDialog({ open, onOpenChange, onAdd, rank, finalFocus }: AddProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="gap-2 p-3 sm:max-w-md" data-testid="add-layer-dialog" finalFocus={finalFocus}>
        <DialogHeader>
          <DialogTitle className="font-hand text-lg font-normal">Add a layer</DialogTitle>
        </DialogHeader>
        {/* Mounted only while open, so every opening starts from an empty search. */}
        {open && <LayerPicker onAdd={onAdd} rank={rank} />}
      </DialogContent>
    </Dialog>
  )
}

function LayerPicker({ onAdd, rank }: Pick<AddProps, 'onAdd' | 'rank'>) {
  const [q, setQ] = useState('')
  const [active, setActive] = useState(0)
  const list = useRef<HTMLDivElement>(null)
  const matches = useMemo(() => searchLayers(listLayerDefs(), q, rank), [q, rank])
  const current = matches[Math.min(active, matches.length - 1)]

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.metaKey || e.ctrlKey) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      const next = (active + (e.key === 'ArrowDown' ? 1 : -1) + matches.length) % (matches.length || 1)
      setActive(next)
      list.current?.querySelectorAll('[role="option"]')[next]?.scrollIntoView({ block: 'nearest' })
    } else if (e.key === 'Enter' && current) {
      e.preventDefault()
      e.stopPropagation()
      onAdd(current.type)
    }
  }
  return (
    <>
      <div className="relative">
        <Search className="pointer-events-none absolute left-2 top-1.5 size-3.5 text-muted-foreground" />
        <input
          autoFocus
          role="combobox"
          aria-expanded
          aria-controls="add-layer-list"
          aria-activedescendant={current ? `add-option-${current.type}` : undefined}
          aria-label="Search a layer"
          data-testid="add-layer-search"
          className="field w-full pl-7"
          placeholder="Search (Conv, LSTM, Dense…)"
          autoComplete="off"
          spellCheck={false}
          value={q}
          onChange={(e) => {
            setQ(e.target.value)
            setActive(0)
          }}
          onKeyDown={onKeyDown}
        />
      </div>
      <div ref={list} id="add-layer-list" role="listbox" aria-label="Layers" className="max-h-[50vh] overflow-y-auto">
        {matches.length === 0 && <p className="p-2 text-muted-foreground">No layer matches “{q.trim()}”. Try Conv, Pool, Linear, LSTM or Attention.</p>}
        {matches.map((d, i) => {
          const cat = categoryOf(d.type)
          const heading = !q.trim() && (i === 0 || categoryKey(matches[i - 1].type) !== categoryKey(d.type))
          return (
            <Fragment key={d.type}>
              {heading && <div className="sticky top-0 bg-popover pt-1.5 pb-0.5 font-hand text-[13px] text-muted-foreground">{cat.label}</div>}
              <button
                type="button"
                role="option"
                id={`add-option-${d.type}`}
                tabIndex={-1}
                aria-selected={d === current}
                data-testid={`add-${d.type}`}
                onClick={() => onAdd(d.type)}
                onMouseMove={() => setActive(i)}
                className={`flex w-full items-baseline gap-2 rounded px-1.5 py-1 text-left ${d === current ? 'bg-accent' : ''}`}
              >
                <span className="size-2.5 shrink-0 rounded-sm border border-black/30" style={{ background: cat.color }} />
                <span className="font-mono text-[12px] font-medium">{d.type}</span>
                <span className="truncate text-[11px] text-muted-foreground">{d.description}</span>
                {d === current && <kbd className="ml-auto shrink-0 font-mono text-[11px] text-muted-foreground">↵</kbd>}
              </button>
            </Fragment>
          )
        })}
      </div>
    </>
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
  undo?: UndoPoint
  inputRank: number
}

const UNDO_TEXT: Record<UndoPoint['label'], [text: string, title: string]> = {
  clear: ['Undo clear', 'Bring back the layers as they were before Clear'],
  reset: ['Undo reset', 'Bring back the network as it was before Reset'],
  delete: ['Undo delete', 'Bring back the deleted layer'],
  edits: ['Back to my edits', 'Return to the network you had before Undo'],
}

/** Focus a field and select its content, so typing replaces the default value. */
function focusField(el: HTMLElement | null | undefined) {
  if (!el) return
  el.focus()
  if (el instanceof HTMLInputElement && el.type === 'text') el.select()
  el.closest('[data-layer-type]')?.scrollIntoView({ block: 'nearest' })
}

const byTestId = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`)

/** First field of a layer card, or its type menu for layers without parameters. */
const firstField = (id: string) =>
  byTestId(`layer-row-${id}`)?.querySelector<HTMLElement>('input.field, select.field[id]') ?? byTestId(`layer-type-${id}`)

export function LayerList({ layers, errors, results, stale, framework, selectedId, dispatch, onSelect, undo, inputRank }: ListProps) {
  const [adding, setAdding] = useState(false)
  const added = useRef<string | null>(null)
  /** Looks up the element to focus once React has updated the list. */
  const pendingFocus = useRef<(() => HTMLElement | null) | null>(null)
  useEffect(() => {
    const el = pendingFocus.current?.()
    pendingFocus.current = null
    focusField(el)
  }, [layers])

  const ids = useRef<string[]>([])
  ids.current = layers.map((l) => l.id)
  const duplicate = useCallback(
    (id: string) => {
      const copy = newId()
      pendingFocus.current = () => firstField(copy)
      dispatch({ type: 'duplicateLayer', id, newId: copy })
    },
    [dispatch],
  )
  const remove = useCallback(
    (id: string) => {
      const i = ids.current.indexOf(id)
      const neighbour = ids.current[i + 1] ?? ids.current[i - 1]
      pendingFocus.current = () => byTestId(neighbour ? `layer-del-${neighbour}` : 'add-layer')
      dispatch({ type: 'removeLayer', id })
    },
    [dispatch],
  )
  const failed = layers.findIndex((l) => results.get(l.id)?.error)
  const all = layers.map((l) => results.get(l.id))

  // Shift+Enter in a layer field: add the next layer without leaving the keyboard.
  const onKeyDown = (e: KeyboardEvent<HTMLElement>) => {
    if (e.key !== 'Enter' || !e.shiftKey || e.metaKey || e.ctrlKey || !(e.target instanceof HTMLInputElement) || adding) return
    e.preventDefault()
    openAdd()
  }
  const openAdd = () => {
    added.current = null
    setAdding(true)
  }
  return (
    <section className="p-3" data-testid="layer-list" onKeyDown={onKeyDown}>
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
          {undo && (
            <button
              type="button"
              data-testid="undo-reset"
              title={UNDO_TEXT[undo.label][1]}
              className="font-medium text-primary underline decoration-dotted underline-offset-2"
              onClick={() => dispatch({ type: 'undoReset' })}
            >
              {UNDO_TEXT[undo.label][0]}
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
            blockedBy={failed >= 0 && failed < i ? failed + 1 : undefined}
            warnings={shownWarnings(all, i)}
            stale={stale}
            selected={selectedId === l.id}
            framework={framework}
            dispatch={dispatch}
            onSelect={onSelect}
            onDuplicate={duplicate}
            onRemove={remove}
          />
        ))}
      </div>
      <button type="button" data-testid="add-layer" title="Add a layer (Shift+Enter in a layer field)" onClick={openAdd} className="btn mt-2 h-8 w-full justify-center border-dashed">
        <Plus className="size-3.5" /> Add a layer
      </button>
      <AddLayerDialog
        open={adding}
        onOpenChange={setAdding}
        rank={guessRank(inputRank, layers)}
        finalFocus={() => {
          // The new row exists by now: the dialog closes in the same update that adds it.
          if (!added.current) return byTestId('add-layer')
          const id = added.current
          requestAnimationFrame(() => focusField(firstField(id)))
          return firstField(id)
        }}
        onAdd={(type) => {
          added.current = newId()
          dispatch({ type: 'addLayer', layerType: type, id: added.current })
          setAdding(false)
        }}
      />
    </section>
  )
}
