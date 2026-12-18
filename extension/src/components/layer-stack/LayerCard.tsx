import { type ParamValue, type Framework, type LayerDef, listLayerDefs, type LayerResult, type DType, getLayerDef, parseParams } from '@/engine'
import { extCategoryKey as categoryKey, EXT_CATEGORY_ORDER as CATEGORY_ORDER, orderByCategory, EXT_CATEGORIES as CATEGORIES, extCategoryOf as categoryOf } from '../../categories'
import { memo, useMemo, type Dispatch, type KeyboardEvent } from 'react'
import type { DraftLayer, ExtensionAction } from '../../state/types'
import { ArrowUp, ArrowDown, X } from 'lucide-react'
import { ParamField } from './ParamField'
import { LayerResultDetails } from './LayerResult'

type VisibleFn = (params: Record<string, ParamValue>, ctx: { framework: Framework }) => boolean

function groupDefs(defs: LayerDef[]): [string, LayerDef[]][] {
  const m = new Map<string, LayerDef[]>()
  for (const d of defs) m.set(categoryKey(d.type), [...(m.get(categoryKey(d.type)) ?? []), d])
  const order = [...CATEGORY_ORDER, ...[...m.keys()].filter((k) => !CATEGORY_ORDER.includes(k))]
  return order.filter((k) => m.has(k)).map((k) => [k, m.get(k)!])
}

const TypeOptions = memo(function TypeOptions() {
  const groups = useMemo(() => groupDefs(orderByCategory(listLayerDefs())), [])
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
})

interface CardProps {
  layer: DraftLayer
  index: number
  count: number
  collapsed: boolean
  errors?: Record<string, string>
  res?: LayerResult
  blockedBy?: number
  stale: boolean
  framework: Framework
  dtype: DType
  dispatch: Dispatch<ExtensionAction>
}

export const LayerCard = memo(function LayerCard({
  layer,
  index,
  count,
  collapsed,
  errors,
  res,
  blockedBy,
  stale,
  framework,
  dtype,
  dispatch,
}: CardProps) {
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
    requestAnimationFrame(() => {
      if (document.activeElement !== target) target.focus()
    })
  }

  const fieldErrors = Object.values(errors ?? {})
  const rowFailed = fieldErrors.length > 0 || Boolean(res?.error && !stale)

  return (
    <div
      id={`layer-row-${layer.id}`}
      data-testid={`layer-row-${layer.id}`}
      data-layer-type={layer.type}
      onKeyDown={onKeyDown}
      className={`sketch scroll-my-3 p-2 ${rowFailed ? 'border-destructive!' : ''}`}
      style={{ background: `color-mix(in oklab, ${cat.color} var(--tint), var(--card))` }}
    >
      <div className="flex items-center gap-1.5">
        <span
          title={cat.label}
          className="flex size-5.5 shrink-0 items-center justify-center rounded-[5px_7px_6px_8px] border-[1.5px] border-black/30 font-mono text-[10.5px] font-semibold tabular-nums text-[#1e1e1e]"
          style={{ background: cat.color }}
        >
          {index + 1}
        </span>

        <select
          aria-label={`Layer ${index + 1} type`}
          data-testid={`layer-type-${layer.id}`}
          className="field min-w-0 flex-1 font-medium"
          value={layer.type}
          onChange={(e) => dispatch({ type: 'changeType', id: layer.id, layerType: e.target.value })}
        >
          {!def && <option value={layer.type}>{layer.type} (unknown)</option>}
          <TypeOptions />
        </select>

        <div className="flex shrink-0 items-center">
          <button
            type="button"
            aria-label="Move up"
            title="Move up (Alt+↑)"
            data-testid={`layer-up-${layer.id}`}
            disabled={index === 0}
            onClick={() => dispatch({ type: 'moveLayer', id: layer.id, dir: -1 })}
            className="btn-ghost size-6 disabled:opacity-25"
          >
            <ArrowUp className="size-3.5" />
          </button>
          <button
            type="button"
            aria-label="Move down"
            title="Move down (Alt+↓)"
            data-testid={`layer-down-${layer.id}`}
            disabled={index === count - 1}
            onClick={() => dispatch({ type: 'moveLayer', id: layer.id, dir: 1 })}
            className="btn-ghost size-6 disabled:opacity-25"
          >
            <ArrowDown className="size-3.5" />
          </button>
          <button
            type="button"
            aria-label="Remove layer"
            title="Remove layer"
            data-testid={`layer-del-${layer.id}`}
            onClick={() => dispatch({ type: 'removeLayer', id: layer.id })}
            className="btn-ghost size-6 hover:text-destructive"
          >
            <X className="size-3.5" />
          </button>
        </div>
      </div>

      {!collapsed && visibleDefs.length > 0 && (
        <div className="mt-2 grid grid-flow-dense grid-cols-3 items-end gap-x-2 gap-y-2">
          {visibleDefs.map((p) => (
            <ParamField
              key={p.key}
              layerId={layer.id}
              layerType={layer.type}
              def={p}
              value={layer.params[p.key]}
              error={errors?.[p.key]}
              dispatch={dispatch}
            />
          ))}
        </div>
      )}

      <LayerResultDetails layerId={layer.id} fieldErrors={fieldErrors} res={res} blockedBy={blockedBy} stale={stale} dtype={dtype} />
    </div>
  )
})
