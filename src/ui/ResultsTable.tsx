import { Fragment, useState, type KeyboardEvent } from 'react'
import { ChevronRight } from 'lucide-react'
import { BYTES_PER_ELEMENT, DTYPE_LABEL, bytesFor, fmt, shapeStr, toMB, type DType, type RunResult } from '@/engine'
import { styleOf } from './palette'
import type { LayerFigures } from './draft'
import { Explanation } from './Explanation'
import { num } from './format'
import { shownWarnings } from './warnings'

/** Megabytes; tiny non-zero sizes read "< 0.01 MB" rather than a misleading "0 MB". */
const mb = (x: number) => (x > 0 && x < 0.005 ? '< 0.01 MB' : `${num(x)} MB`)

interface Props {
  result: RunResult | null
  /** Figures before the last change, and with the other framework: shown in the explanation. */
  previous?: Map<string, LayerFigures>
  otherFramework?: Map<string, LayerFigures>
  /** Layers on the left that the last calculation has not seen. */
  pendingLayers: number
  dtype: DType
  /** Layer types that make the loaded model special. */
  keyBlocks: readonly string[]
  moreColumns: boolean
  selectedId: string | null
  onSelect: (id: string) => void
  /** Open the inside view of a composite layer (LSTM, attention…). */
  onOpenInside?: (id: string) => void
}

const TH = 'sticky top-0 z-10 bg-card px-1.5 py-1.5 align-bottom text-left text-[11px] font-medium text-muted-foreground border-b-[1.5px] border-border wrap-anywhere'
const TD = 'px-1.5 py-1 align-top wrap-anywhere font-mono tabular-nums'
const DEFAULT_WIDTHS = [7, 24, 24, 24, 21]
const EXPANDED_WIDTHS = [6, 15, 13, 13, 9.5, 7.5, 12, 12, 12]

/** Permit narrow columns to wrap between groups of digits. */
const count = (value: number) => fmt(value).replaceAll('\u202f', ' ')

export function ResultsTable({ result, previous, otherFramework, pendingLayers, dtype, keyBlocks, moreColumns, selectedId, onSelect, onOpenInside }: Props) {
  const [open, setOpen] = useState<Set<string>>(() => new Set())
  if (!result)
    return (
      <p className="m-3 max-w-md text-muted-foreground" data-testid="results-empty">
        No result yet. Fix the fields outlined in red on the left, then press <strong className="font-medium text-foreground">Calculate</strong>.
      </p>
    )
  if (result.layers.length === 0 && pendingLayers > 0)
    return (
      <p className="m-3 max-w-md text-muted-foreground" data-testid="results-empty">
        Press <strong className="font-medium text-foreground">Calculate</strong> to see the shapes and parameters of your {pendingLayers === 1 ? 'layer' : `${pendingLayers} layers`}.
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
  const columnCount = moreColumns ? 9 : 5
  return (
    <table className="w-full table-fixed border-separate border-spacing-0 text-[12px]" data-testid="results-table">
      <colgroup>
        {(moreColumns ? EXPANDED_WIDTHS : DEFAULT_WIDTHS).map((width, column) => <col key={column} style={{ width: `${width}%` }} />)}
      </colgroup>
      <thead>
        <tr>
          <th className={TH}>#</th>
          <th className={TH}>Type</th>
          <th className={TH}>Input shape</th>
          <th className={TH}>Output shape</th>
          {moreColumns && <th className={`${TH} text-right`}>Weights</th>}
          {moreColumns && <th className={`${TH} text-right`}>Biases</th>}
          <th className={`${TH} text-right`}>Trainable params</th>
          {moreColumns && <th className={`${TH} text-right`}>Cumulative</th>}
          {moreColumns && <th className={`${TH} text-right`} title={`Output activation: elements, and megabytes in ${DTYPE_LABEL[dtype]} (${BYTES_PER_ELEMENT[dtype]} B/element)`}>
            Activations
          </th>}
        </tr>
      </thead>
      <tbody>
        {result.layers.map((l, i) => {
          const role = styleOf(l.type, keyBlocks)
          const isOpen = open.has(l.id)
          const bad = !!l.error
          const skipped = !bad && l.input === null
          const notes = shownWarnings(result.layers, i)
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
                } ${skipped ? 'text-muted-foreground' : ''} ${selectedId === l.id ? 'bg-primary/10' : ''}`}
              >
                <td className={`${TD} border-b border-border/60`}>
                  <span className="flex items-center gap-1">
                    <ChevronRight className={`size-3 shrink-0 text-muted-foreground transition-transform ${isOpen ? 'rotate-90' : ''}`} aria-hidden />
                    {i + 1}
                  </span>
                </td>
                <td className="border-b border-border/60 px-1.5 py-1 align-top">
                  <div className="flex flex-wrap items-start gap-x-1.5 gap-y-0.5">
                    <span
                      title={role.name}
                      className="max-w-full wrap-anywhere rounded-[4px_6px_5px_7px] border border-black/15 px-1.5 py-px font-medium text-[#1e1e1e] dark:border-white/10 dark:text-foreground"
                      style={{ background: `color-mix(in oklab, ${role.color} var(--chip), transparent)` }}
                    >
                      {l.type}
                    </span>
                    {l.internals && !bad && !skipped && onOpenInside && (
                      <button
                        type="button"
                        className="rounded-[4px_6px_5px_7px] border border-dashed border-primary/70 px-1.5 font-hand text-[13px] leading-[18px] whitespace-nowrap text-primary hover:bg-accent focus-visible:outline-2 focus-visible:outline-ring"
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
                  </div>
                </td>
                <td className={`${TD} border-b border-border/60`}>{shapeStr(l.input)}</td>
                <td className={`${TD} border-b border-border/60`}>{bad ? 'error' : shapeStr(l.output)}</td>
                {moreColumns && <td className={`${TD} border-b border-border/60 text-right`}>{skipped || bad ? '—' : count(l.weights)}</td>}
                {moreColumns && <td className={`${TD} border-b border-border/60 text-right`}>{skipped || bad ? '—' : count(l.biases)}</td>}
                <td className={`${TD} border-b border-border/60 text-right`}>{skipped || bad ? '—' : count(l.trainable)}</td>
                {moreColumns && <td className={`${TD} border-b border-border/60 text-right`}>{skipped || bad ? '—' : count(l.cumulative)}</td>}
                {moreColumns && <td className={`${TD} border-b border-border/60 text-right`}>
                  {skipped || bad ? (
                    '—'
                  ) : (
                    <>
                      {count(l.activationElements)} <span className="inline-block max-w-full text-muted-foreground">{mb(toMB(bytesFor(l.activationElements, dtype)))}</span>
                    </>
                  )}
                </td>}
              </tr>
              {bad && (
                <tr data-testid={`result-error-${l.id}`} className="bg-destructive/10 text-destructive">
                  <td />
                  <td colSpan={columnCount - 1} className="border-b border-border/60 px-2 pb-1.5">
                    <span className="sticky left-2 block max-w-[min(60rem,calc(100cqw-3rem))]">{l.error}</span>
                  </td>
                </tr>
              )}
              {isOpen && (
                <tr>
                  <td colSpan={columnCount} className="border-b border-border bg-muted/40">
                    <Explanation res={l} notes={notes} previous={previous?.get(l.id)} other={otherFramework?.get(l.id)} framework={result.framework} onOpenInside={onOpenInside} />
                  </td>
                </tr>
              )}
            </Fragment>
          )
        })}
      </tbody>
      <tfoot>
        <tr className="font-semibold">
          <td className={TD} colSpan={4}>{result.ok ? 'Total' : 'Total before the error'}</td>
          {moreColumns && <td className={`${TD} text-right`}>{count(result.totalWeights)}</td>}
          {moreColumns && <td className={`${TD} text-right`}>{count(result.totalBiases)}</td>}
          <td className={`${TD} text-right`}>{count(result.totalTrainable)}</td>
          {moreColumns && <td className={TD} />}
          {moreColumns && <td className={`${TD} text-right`}>{count(result.totalActivationElements)}</td>}
        </tr>
      </tfoot>
    </table>
  )
}
