import { fmt, shapeStr, type DType, type RunResult } from '@/engine'
import { MemoryPanel } from './MemoryPanel'

interface Props {
  result: RunResult | null
  dtype: DType
  /** Select and show the layer that stopped the calculation. */
  onGoToLayer: (id: string) => void
  onDtype: (dtype: DType) => void
}

const LABEL = 'font-hand text-[13px] leading-tight text-muted-foreground'

export function SummaryStrip({ result, dtype, onGoToLayer, onDtype }: Props) {
  const failure = result?.errors[0]
  const partial = failure ? ' (partial)' : ''
  return (
    <div className="flex flex-wrap items-center gap-x-8 gap-y-1 border-b-[1.5px] border-border bg-background px-3 py-2" data-testid="summary">
      <div className="flex min-w-0 flex-col">
        <span className={LABEL}>Output shape</span>
        <span className="truncate font-mono text-[15px] font-semibold tabular-nums" data-testid="summary-output-shape">
          {failure && failure.index >= 0 ? (
            <button type="button" className="font-sans text-[13px] font-medium text-destructive underline decoration-dotted underline-offset-2" data-testid="summary-error" onClick={() => onGoToLayer(failure.id)}>
              Stopped at layer {failure.index + 1}
            </button>
          ) : result ? (
            shapeStr(result.output)
          ) : (
            '—'
          )}
        </span>
      </div>
      <div className="flex flex-col">
        <span className={LABEL}>Trainable params{partial}</span>
        <span className="font-mono text-[15px] font-semibold tabular-nums" data-testid="summary-total-params">
          {result ? fmt(result.totalTrainable) : '—'}
          {result && result.totalNonTrainable > 0 && (
            <span className="ml-2 text-[12px] font-normal text-muted-foreground" data-testid="summary-non-trainable">
              + {fmt(result.totalNonTrainable)} non-trainable
            </span>
          )}
        </span>
      </div>
      {result && <MemoryPanel result={result} dtype={dtype} onDtype={onDtype} />}
    </div>
  )
}
