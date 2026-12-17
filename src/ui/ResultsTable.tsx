import { Fragment, useState, type KeyboardEvent } from 'react'
import { BYTES_PER_ELEMENT, DTYPE_LABEL, bytesFor, fmt, getLayerDef, shapeStr, toMB, type DType, type RunResult } from '@/engine'
import { categoryOf } from './categories'
import { Explanation } from './Explanation'
import { num } from './format'

/** Megabytes; tiny non-zero sizes read "< 0.01 MB" rather than a misleading "0 MB". */
const mb = (x: number) => (x > 0 && x < 0.005 ? '< 0.01 MB' : `${num(x)} MB`)

interface Props {
  result: RunResult | null
  dtype: DType
  selectedId: string | null
  onSelect: (id: string) => void
  /** Open the inside view of a composite layer (LSTM, attention…). */
  onOpenInside?: (id: string) => void
}

const TH = 'sticky top-0 z-10 bg-card px-2 py-1.5 text-left text-[11px] font-medium text-muted-foreground border-b-[1.5px] border-border whitespace-nowrap'
const TD = 'px-2 py-1 whitespace-nowrap font-mono tabular-nums'

export function ResultsTable({ result, dtype, selectedId, onSelect, onOpenInside }: Props) {
  const [open, setOpen] = useState<Set<string>>(() => new Set())
  if (!result)
    return (
      <p className="m-3 max-w-md text-muted-foreground" data-testid="results-empty">
        No result yet. Fix the fields outlined in red on the left, then press <strong className="font-medium text-foreground">Calculate</strong>.
      </p>
    )
  if (result.layers.length === 0)
    return (
      <p className="m-3 max-w-md text-muted-foreground" data-testid="results-empty">
        The network has no layers. Add a layer on the left or pick an example in <strong className="font-medium text-foreground">Presets</strong>, then press{' '}
        <strong className="font-medium text-foreground">Calculate</strong>.
      </p>
    )
  const toggle = (id: string) => {
    onSelect(id)
    setOpen((s) => {
      const n = new Set(s)
      if (n.has(id)) n.delete(id)
      else n.add(id)
      return n
    })
  }
  const onKey = (e: KeyboardEvent<HTMLTableRowElement>, id: string) => {
    if (e.target !== e.currentTarget) return
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      toggle(id)
    }
  }
  return (
    <table className="min-w-[44rem] border-separate border-spacing-0 text-[12px]" data-testid="results-table">
      <thead>
        <tr>
          <th className={TH}>#</th>
          <th className={TH}>Type</th>
          <th className={TH}>Input shape</th>
          <th className={TH}>Output shape</th>
          <th className={`${TH} text-right`}>Weights</th>
          <th className={`${TH} text-right`}>Biases</th>
          <th className={`${TH} text-right`}>Total</th>
          <th className={`${TH} text-right`}>Cumulative</th>
          <th className={`${TH} text-right`} title={`Output activation: elements, and megabytes in ${DTYPE_LABEL[dtype]} (${BYTES_PER_ELEMENT[dtype]} B/element)`}>
            Activations
          </th>
        </tr>
      </thead>
      <tbody>
        {result.layers.map((l, i) => {
          const cat = categoryOf(getLayerDef(l.type)?.category)
          const isOpen = open.has(l.id)
          const bad = !!l.error
          const skipped = !bad && l.input === null
          return (
            <Fragment key={l.id}>
              <tr
                data-testid={`result-row-${l.id}`}
                tabIndex={0}
                aria-expanded={isOpen}
                onClick={() => toggle(l.id)}
                onKeyDown={(e) => onKey(e, l.id)}
                className={`cursor-pointer outline-none hover:bg-accent focus-visible:bg-accent focus-visible:ring-2 focus-visible:ring-primary/50 ${
                  bad ? 'bg-destructive/10 text-destructive' : ''
                } ${skipped ? 'opacity-50' : ''} ${selectedId === l.id ? 'bg-primary/10' : ''}`}
              >
                <td className={`${TD} border-b border-border/60`}>{i + 1}</td>
                <td className="border-b border-border/60 px-2 py-1 whitespace-nowrap">
                  <span
                    title={cat.label}
                    className="rounded-[4px_6px_5px_7px] border border-black/15 px-1.5 py-px font-medium text-[#1e1e1e] dark:border-white/10 dark:text-foreground"
                    style={{ background: `color-mix(in oklab, ${cat.color} var(--chip), transparent)` }}
                  >
                    {l.type}
                  </span>
                  {l.internals && !bad && !skipped && onOpenInside && (
                    <button
                      type="button"
                      className="ml-1.5 rounded-[4px_6px_5px_7px] border border-dashed border-primary/70 px-1.5 font-hand text-[13px] leading-[18px] text-primary hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring"
                      data-testid={`inside-open-${l.id}`}
                      title="See what happens inside this layer"
                      onClick={(e) => {
                        e.stopPropagation()
                        onSelect(l.id)
                        onOpenInside(l.id)
                      }}
                      onKeyDown={(e) => e.stopPropagation()}
                    >
                      Inside ↗
                    </button>
                  )}
                </td>
                <td className={`${TD} border-b border-border/60`}>{shapeStr(l.input)}</td>
                <td className={`${TD} border-b border-border/60`}>{bad ? 'error' : shapeStr(l.output)}</td>
                <td className={`${TD} border-b border-border/60 text-right`}>{skipped || bad ? '—' : fmt(l.weights)}</td>
                <td className={`${TD} border-b border-border/60 text-right`}>{skipped || bad ? '—' : fmt(l.biases)}</td>
                <td className={`${TD} border-b border-border/60 text-right`}>{skipped || bad ? '—' : fmt(l.trainable)}</td>
                <td className={`${TD} border-b border-border/60 text-right`}>{skipped || bad ? '—' : fmt(l.cumulative)}</td>
                <td className={`${TD} border-b border-border/60 text-right`}>
                  {skipped || bad ? (
                    '—'
                  ) : (
                    <>
                      {fmt(l.activationElements)} <span className="text-muted-foreground">· {mb(toMB(bytesFor(l.activationElements, dtype)))}</span>
                    </>
                  )}
                </td>
              </tr>
              {bad && (
                <tr data-testid={`result-error-${l.id}`} className="bg-destructive/10 text-destructive">
                  <td />
                  <td colSpan={8} className="border-b border-border/60 px-2 pb-1.5">
                    {l.error}
                  </td>
                </tr>
              )}
              {isOpen && (
                <tr>
                  <td colSpan={9} className="border-b border-border bg-muted/40">
                    <Explanation res={l} onOpenInside={onOpenInside} />
                  </td>
                </tr>
              )}
            </Fragment>
          )
        })}
      </tbody>
      <tfoot>
        <tr className="font-semibold">
          <td className={TD} colSpan={4}>Total</td>
          <td className={`${TD} text-right`}>{fmt(result.totalWeights)}</td>
          <td className={`${TD} text-right`}>{fmt(result.totalBiases)}</td>
          <td className={`${TD} text-right`}>{fmt(result.totalTrainable)}</td>
          <td className={TD} />
          <td className={`${TD} text-right`}>{fmt(result.totalActivationElements)}</td>
        </tr>
      </tfoot>
    </table>
  )
}
