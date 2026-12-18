import { type LayerResult, type DType, bytesFor, shapeStr, DTYPE_LABEL } from '@/engine'
import { useState } from 'react'
import { splitNonTrainable, fmtCount, formatMBExact, formatMB, formatMiB } from '../../format/numbers'
import { ChevronDown, ChevronRight } from 'lucide-react'
import { texToPlain, joinSteps } from '../../format/tex'

export function LayerResultDetails({ layerId, fieldErrors, res, blockedBy, stale, dtype }: {
  layerId: string
  fieldErrors: string[]
  res?: LayerResult
  blockedBy?: number
  stale: boolean
  dtype: DType
}) {
  const [detailsOpen, setDetailsOpen] = useState(false)
  const hasRes = Boolean(res && res.input && res.output)
  const actBytes = res ? bytesFor(res.activationElements, dtype) : 0
  const split = splitNonTrainable(res?.params ?? [])
  const warnings = res && !stale ? res.warnings : []

  return (
    <div
      data-testid={`layer-result-${layerId}`}
      className="mt-2 border-t border-dashed border-border pt-1.5 text-[11px]"
    >
      {fieldErrors.length > 0 ? (
        <ul className="space-y-0.5 text-destructive" data-testid={`layer-errors-${layerId}`}>
          {fieldErrors.map((m) => (
            <li key={m}>{m}</li>
          ))}
        </ul>
      ) : res?.error && !stale ? (
        <p className="text-destructive" data-testid={`layer-error-${layerId}`}>
          {res.error}
        </p>
      ) : hasRes && res ? (
        <>
          <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5 font-mono tabular-nums">
            <span
              data-testid={`layer-output-${layerId}`}
              className={stale ? 'text-muted-foreground' : 'font-medium text-foreground'}
              title={`Input ${shapeStr(res.input)} → Output ${shapeStr(res.output)}`}
            >
              → {shapeStr(res.output)}
            </span>

            <div className="flex items-baseline gap-2 text-muted-foreground">
              <span
                data-testid={`layer-params-${layerId}`}
                title={`${fmtCount(res.weights)} weights + ${fmtCount(res.biases)} biases (trainable)`}
              >
                {fmtCount(res.trainable)} params
              </span>
              <span data-testid={`layer-cum-${layerId}`} title="Cumulative trainable parameters">
                total so far {fmtCount(res.cumulative)}
              </span>
              <button
                type="button"
                data-testid={`layer-details-toggle-${layerId}`}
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
              data-testid={`layer-warnings-${layerId}`}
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
              data-testid={`layer-details-${layerId}`}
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
  )
}
