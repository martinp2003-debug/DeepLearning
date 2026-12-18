import {
  Fragment,
  memo,
  useMemo,
  useState,
  type Dispatch,
  type KeyboardEvent,
} from 'react'
import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, Plus, X } from 'lucide-react'
import {
  DTYPE_LABEL,
  bytesFor,
  getLayerDef,
  listLayerDefs,
  parseParams,
  shapeStr,
  type DType,
  type Framework,
  type LayerDef,
  type LayerResult,
  type ParamValue,
} from '@/engine'
import {
  EXT_CATEGORIES as CATEGORIES,
  EXT_CATEGORY_ORDER as CATEGORY_ORDER,
  extCategoryKey as categoryKey,
  extCategoryOf as categoryOf,
  orderByCategory,
} from '../categories'
import { helpFor } from '@/ui/glossary'
import { fmtCount, formatMB, formatMBExact, formatMiB, joinSteps, splitNonTrainable, texToPlain } from '../format'
import type { DraftLayer, ExtensionAction } from '../state'

type VisibleFn = (params: Record<string, ParamValue>, ctx: { framework: Framework }) => boolean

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

/** List-valued params get two grid columns so `16, 32, 96, 256` never truncates. */
const WIDE_KEYS = new Set(['block_out_channels', 'attention_levels', 'hint_channels', 'shape'])

interface FieldProps {
  layerId: string
  layerType: string
  def: LayerDef['params'][number]
  value: string | boolean | undefined
  error?: string
  dispatch: Dispatch<ExtensionAction>
}

/** Module-level memoized input so typing never loses focus or caret position. */
const ParamField = memo(function ParamField({ layerId, layerType, def, value, error, dispatch }: FieldProps) {
  const id = `param-${layerId}-${def.key}`
  const set = (v: string | boolean) => dispatch({ type: 'setParam', id: layerId, key: def.key, value: v })
  const help = helpFor(layerType, def)
  const wide = WIDE_KEYS.has(def.key) || (def.kind === 'ints' && typeof value === 'string' && value.length > 9)

  let control
  if (def.kind === 'bool') {
    control = (
      <span className="flex h-[1.625rem] items-center">
        <input
          id={id}
          data-testid={id}
          type="checkbox"
          title={help}
          className="size-3.5 accent-primary"
          checked={value === true || value === 'true'}
          onChange={(e) => set(e.target.checked)}
        />
      </span>
    )
  } else if (def.kind === 'enum') {
    control = (
      <select
        id={id}
        data-testid={id}
        title={error ?? help}
        className="field w-full"
        value={String(value ?? def.default)}
        aria-invalid={error ? true : undefined}
        onChange={(e) => set(e.target.value)}
      >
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
        title={error ?? help}
        value={typeof value === 'string' ? value : ''}
        autoComplete="off"
        spellCheck={false}
        aria-invalid={error ? true : undefined}
        onChange={(e) => set(e.target.value)}
      />
    )
  }

  return (
    <div className={`flex min-w-0 flex-col ${wide ? 'col-span-2' : ''} ${def.kind === 'bool' ? 'justify-end' : ''}`}>
      <label
        htmlFor={id}
        title={help}
        className={`mb-0.5 block w-fit text-[10.5px] leading-tight text-muted-foreground ${
          help ? 'cursor-help underline decoration-border decoration-dotted underline-offset-2' : ''
        }`}
      >
        {breakable(def.label)}
      </label>
      {control}
    </div>
  )
})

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

const LayerCard = memo(function LayerCard({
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
  const [detailsOpen, setDetailsOpen] = useState(false)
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

  const hasRes = Boolean(res && res.input && res.output)
  const fieldErrors = Object.values(errors ?? {})
  const rowFailed = fieldErrors.length > 0 || Boolean(res?.error && !stale)
  const actBytes = res ? bytesFor(res.activationElements, dtype) : 0
  const split = splitNonTrainable(res?.params ?? [])
  const warnings = res && !stale ? res.warnings : []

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

      <div
        data-testid={`layer-result-${layer.id}`}
        className="mt-2 border-t border-dashed border-border pt-1.5 text-[11px]"
      >
        {fieldErrors.length > 0 ? (
          <ul className="space-y-0.5 text-destructive" data-testid={`layer-errors-${layer.id}`}>
            {fieldErrors.map((m) => (
              <li key={m}>{m}</li>
            ))}
          </ul>
        ) : res?.error && !stale ? (
          <p className="text-destructive" data-testid={`layer-error-${layer.id}`}>
            {res.error}
          </p>
        ) : hasRes && res ? (
          <>
            <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5 font-mono tabular-nums">
              <span
                data-testid={`layer-output-${layer.id}`}
                className={stale ? 'text-muted-foreground' : 'font-medium text-foreground'}
                title={`Input ${shapeStr(res.input)} → Output ${shapeStr(res.output)}`}
              >
                → {shapeStr(res.output)}
              </span>

              <div className="flex items-baseline gap-2 text-muted-foreground">
                <span
                  data-testid={`layer-params-${layer.id}`}
                  title={`${fmtCount(res.weights)} weights + ${fmtCount(res.biases)} biases (trainable)`}
                >
                  {fmtCount(res.trainable)} params
                </span>
                <span data-testid={`layer-cum-${layer.id}`} title="Cumulative trainable parameters">
                  total so far {fmtCount(res.cumulative)}
                </span>
                <button
                  type="button"
                  data-testid={`layer-details-toggle-${layer.id}`}
                  aria-expanded={detailsOpen}
                  onClick={() => setDetailsOpen((v) => !v)}
                  className="inline-flex cursor-pointer items-center font-sans text-[10.5px] text-muted-foreground hover:text-foreground"
                >
                  {detailsOpen ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
                  Details
                </button>
              </div>
            </div>

            {warnings.length > 0 && (
              <ul
                data-testid={`layer-warnings-${layer.id}`}
                role="alert"
                className="mt-1.5 space-y-0.5 rounded-[5px_6px_5px_7px] border border-amber-500/70 bg-amber-300/20 px-2 py-1 font-sans text-[11px] leading-snug text-amber-900 dark:text-amber-200"
              >
                {warnings.map((w) => (
                  <li key={w} className="flex gap-1">
                    <span aria-hidden>⚠</span>
                    <span>{w}</span>
                  </li>
                ))}
              </ul>
            )}

            {detailsOpen && (
              <div
                data-testid={`layer-details-${layer.id}`}
                className="mt-1.5 space-y-1.5 rounded-[5px_6px_5px_7px] border border-border/75 bg-background/85 p-2 font-sans text-[11px]"
              >
                <div className="flex items-baseline justify-between gap-2 font-mono text-[10.5px] tabular-nums">
                  <span className="text-muted-foreground">Shape</span>
                  <span>
                    {shapeStr(res.input)} → {shapeStr(res.output)}
                  </span>
                </div>

                <div className="flex items-baseline justify-between gap-2 font-mono text-[10.5px] tabular-nums">
                  <span className="text-muted-foreground">Params</span>
                  <span>
                    {fmtCount(res.weights)} weights + {fmtCount(res.biases)} biases
                    {split.frozen > 0 ? ` + ${fmtCount(split.frozen)} frozen` : ''}
                    {split.buffers > 0 ? ` + ${fmtCount(split.buffers)} buffer` : ''}
                  </span>
                </div>

                <div className="flex items-baseline justify-between gap-2 font-mono text-[10.5px] tabular-nums">
                  <span className="text-muted-foreground">Activations ({DTYPE_LABEL[dtype]})</span>
                  <span>
                    {fmtCount(res.activationElements)} (<span title={formatMBExact(actBytes)}>{formatMB(actBytes)}</span> · {formatMiB(actBytes)})
                  </span>
                </div>

                {res.params.length > 0 && (
                  <div className="border-t border-dashed border-border/70 pt-1">
                    <div className="mb-0.5 text-[10.5px] font-medium text-muted-foreground">
                      Tensors &amp; buffers
                    </div>
                    <ul className="space-y-0.5 font-mono text-[10.5px] tabular-nums">
                      {res.params.map((g, gi) => (
                        <li key={`${g.name}-${gi}`} className="flex items-baseline justify-between gap-2">
                          <span className="truncate">
                            {g.name}{' '}
                            <span className="text-muted-foreground">
                              ({g.shape.join('×')}){g.trainable ? '' : g.kind === 'buffer' ? ' · buffer' : ' · frozen'}
                            </span>
                          </span>
                          <span className="shrink-0">{fmtCount(g.count)}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {res.explain.length > 0 && (
                  <div className="border-t border-dashed border-border/70 pt-1 space-y-1">
                    <div className="text-[10.5px] font-medium text-muted-foreground">Formulas</div>
                    {res.explain.map((sec) => (
                      <div key={sec.title} className="space-y-0.5">
                        <div className="text-[10px] font-medium uppercase tracking-wide text-muted-foreground">
                          {sec.title}
                        </div>
                        {sec.steps.map((st, si) => {
                          const parts = [st.formula, st.substitution, st.result]
                            .filter((x): x is string => Boolean(x))
                            .map(texToPlain)
                          const label = texToPlain(st.label ?? '')
                          return (
                            <div key={si} className="text-[10.5px] leading-snug">
                              {label && <span className="text-muted-foreground">{label}: </span>}
                              <span className="font-mono break-words">{joinSteps(parts)}</span>
                            </div>
                          )
                        })}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </>
        ) : (
          <span className="italic text-muted-foreground">
            {!res || stale
              ? 'Not calculated yet — press Calculate'
              : blockedBy
                ? `Waiting for layer ${blockedBy} to be fixed`
                : '—'}
          </span>
        )}
      </div>
    </div>
  )
})

interface StackProps {
  layers: DraftLayer[]
  errors: Record<string, Record<string, string>>
  results: Map<string, LayerResult>
  stale: boolean
  framework: Framework
  dtype: DType
  dispatch: Dispatch<ExtensionAction>
  onOpenAdd: () => void
}

export function LayerStack({
  layers,
  errors,
  results,
  stale,
  framework,
  dtype,
  dispatch,
  onOpenAdd,
}: StackProps) {
  const [collapsed, setCollapsed] = useState(false)
  const failedIndex = layers.findIndex((l) => results.get(l.id)?.error)

  return (
    <section className="px-2.5 py-2.5" data-testid="layer-list">
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <div className="flex items-baseline gap-1.5">
          <h2 className="font-hand text-[15px] leading-none">Layers</h2>
          <span className="font-mono text-[10.5px] text-muted-foreground" data-testid="layer-count">
            ({layers.length})
          </span>
        </div>

        <div className="flex items-baseline gap-2.5 text-[11px] text-muted-foreground">
          {layers.length > 0 && (
            <button
              type="button"
              data-testid="toggle-collapse-params"
              onClick={() => setCollapsed((v) => !v)}
              className="cursor-pointer underline decoration-dotted underline-offset-2 hover:text-foreground"
            >
              {collapsed ? 'Show parameters' : 'Hide parameters'}
            </button>
          )}
          <button
            type="button"
            data-testid="reset-architecture"
            onClick={() => dispatch({ type: 'reset' })}
            className="cursor-pointer underline decoration-dotted underline-offset-2 hover:text-foreground"
          >
            Reset
          </button>
          <button
            type="button"
            data-testid="clear-layers"
            onClick={() => dispatch({ type: 'clearLayers' })}
            className="cursor-pointer underline decoration-dotted underline-offset-2 hover:text-foreground"
          >
            Clear
          </button>
        </div>
      </div>

      {layers.length === 0 && (
        <p
          className="sketch border-dashed px-3 py-4 text-center text-[12px] text-muted-foreground shadow-none"
          data-testid="layers-empty"
        >
          No layers yet. Add one below or pick a model in <strong className="text-foreground">Presets</strong>.
        </p>
      )}

      <div className="flex flex-col gap-2">
        {layers.map((l, i) => (
          <LayerCard
            key={l.id}
            layer={l}
            index={i}
            count={layers.length}
            collapsed={collapsed}
            errors={errors[l.id]}
            res={results.get(l.id)}
            blockedBy={failedIndex >= 0 && failedIndex < i ? failedIndex + 1 : undefined}
            stale={stale}
            framework={framework}
            dtype={dtype}
            dispatch={dispatch}
          />
        ))}
      </div>

      <button
        type="button"
        data-testid="add-layer"
        onClick={onOpenAdd}
        className="btn mt-2.5 h-8 w-full justify-center border-dashed"
      >
        <Plus className="size-3.5" />
        Add a layer
      </button>
    </section>
  )
}
