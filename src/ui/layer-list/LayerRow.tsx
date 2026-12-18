import { type ParamValue, type Framework, type LayerResult, getLayerDef, parseParams, shapeStr, fmt, listLayerDefs, type LayerDef } from '@/engine'
import type { DraftLayer, Action } from '../draft/types'
import { type Dispatch, memo, useMemo, type KeyboardEvent } from 'react'
import { CATEGORIES, categoryKey, CATEGORY_ORDER } from '../categories'
import { styleOf } from '../palette'
import { ChevronRight, Copy, ArrowUp, ArrowDown, X } from 'lucide-react'
import { shapeLabel } from '../viz3d/layout'
import { ParamField } from './ParamField'

type VisibleFn = (params: Record<string, ParamValue>, ctx: { framework: Framework }) => boolean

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
  stale: boolean
  selected: boolean
  /** Unfolded: parameters and actions are visible. */
  open: boolean
  onToggle: (id: string) => void
  framework: Framework
  keyBlocks: readonly string[]
  dispatch: Dispatch<Action>
  onSelect: (id: string) => void
  onDuplicate: (id: string) => void
  onRemove: (id: string) => void
}

export const LayerRow = memo(function LayerRow({ layer, index, count, errors, res, blockedBy, stale, selected, open, onToggle, framework, keyBlocks, dispatch, onSelect, onDuplicate, onRemove }: RowProps) {
  const def = getLayerDef(layer.type)
  const role = styleOf(layer.type, keyBlocks)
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
  const bad = fieldErrors.length > 0 || (!!res?.error && !stale)
  return (
    <div
      id={`layer-row-${layer.id}`}
      data-testid={`layer-row-${layer.id}`}
      data-layer-type={layer.type}
      data-card
      onKeyDown={onKeyDown}
      onFocusCapture={() => onSelect(layer.id)}
      className={`group/row sketch scroll-my-3 ${open ? 'p-2' : 'px-1.5 py-1 shadow-none'} ${selected ? 'ring-2 ring-primary/50' : ''} ${bad ? 'border-destructive!' : ''}`}
      style={{ background: `color-mix(in oklab, ${role.color} var(--tint), var(--card))` }}
    >
      <div className="flex items-center gap-1">
        <button
          type="button"
          aria-expanded={open}
          aria-label={`Layer ${index + 1}, ${layer.type}`}
          title={open ? 'Fold' : 'Edit this layer'}
          data-testid={`layer-toggle-${layer.id}`}
          className="flex min-w-0 flex-1 items-center gap-1.5 rounded text-left focus-visible:outline-2 focus-visible:outline-ring"
          onClick={() => onToggle(layer.id)}
        >
          <span
            title={role.name}
            className="flex size-5 shrink-0 items-center justify-center rounded-[5px_7px_6px_8px] border-[1.5px] border-black/30 font-mono text-[10.5px] font-semibold tabular-nums text-[#1e1e1e]"
            style={{ background: role.color }}
          >
            {index + 1}
          </span>
          <span className="min-w-0 truncate text-[12.5px] font-medium">{layer.type}</span>
          {!open && (
            <span data-testid={`layer-out-${layer.id}`} className={`ml-auto shrink-0 font-mono text-[10.5px] tabular-nums ${bad ? 'text-destructive' : 'text-muted-foreground'} ${stale ? 'opacity-60' : ''}`}>
              {bad ? 'to fix' : hasRes ? shapeLabel(res.output!.slice(1)) : '—'}
            </span>
          )}
          <ChevronRight aria-hidden className={`size-3 shrink-0 text-muted-foreground transition-transform ${open ? 'ml-auto rotate-90' : ''}`} />
        </button>
        <span className="shrink-0 opacity-0 group-hover/row:opacity-100 group-focus-within/row:opacity-100">
          <IconBtn label="Delete" testid={`layer-del-${layer.id}`} onClick={() => onRemove(layer.id)}>
            <X className="size-3.5" />
          </IconBtn>
        </span>
      </div>
      {open && (<>
      <div className="mt-2 flex items-center gap-1">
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
        <IconBtn label="Duplicate" testid={`layer-dup-${layer.id}`} onClick={() => onDuplicate(layer.id)}>
          <Copy className="size-3.5" />
        </IconBtn>
        <IconBtn label="Move up (Alt+↑)" testid={`layer-up-${layer.id}`} disabled={index === 0} onClick={() => dispatch({ type: 'moveLayer', id: layer.id, dir: -1 })}>
          <ArrowUp className="size-3.5" />
        </IconBtn>
        <IconBtn label="Move down (Alt+↓)" testid={`layer-down-${layer.id}`} disabled={index === count - 1} onClick={() => dispatch({ type: 'moveLayer', id: layer.id, dir: 1 })}>
          <ArrowDown className="size-3.5" />
        </IconBtn>
      </div>
      {visibleDefs.length > 0 && (
        <div className="mt-2 grid grid-cols-2 items-end gap-x-2 gap-y-2">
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
      </>)}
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
