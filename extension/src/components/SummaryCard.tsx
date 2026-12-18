import { type RunResult, type DType, estimateMemory, shapeStr, DTYPE_LABEL } from '@/engine'
import { useState } from 'react'
import { splitNonTrainable, fmtCount, formatMBExact, formatMB } from '../format/numbers'
import { ChevronDown, ChevronRight } from 'lucide-react'
import { InferenceMemory } from './summary/InferenceMemory'
import { TrainingMemory } from './summary/TrainingMemory'

interface Props {
  result: RunResult | null
  dtype: DType
  dirty: boolean
  onGoToLayer: (id: string) => void
}

export function SummaryCard({ result, dtype, dirty, onGoToLayer }: Props) {
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [trainingOpen, setTrainingOpen] = useState(false)

  const failure = result?.errors[0]
  const partial = failure ? ' (partial)' : ''
  const nonTrainable = splitNonTrainable(result?.layers.flatMap((l) => l.params) ?? [])
  const inference = result ? estimateMemory(result, { dtype }) : null

  return (
    <section className="sketch mx-2.5 mt-2.5 bg-card p-2.5" data-testid="summary">
      <div className="flex min-h-5 items-center justify-between gap-2">
        <span className="font-hand text-[14px] leading-none text-muted-foreground">
          Summary{partial}
        </span>
        {dirty ? (
          <span
            data-testid="dirty-indicator"
            role="status"
            className="inline-flex items-center gap-1 rounded-[5px_7px_6px_8px] border border-amber-500/70 bg-amber-300/20 px-1.5 py-0.5 text-[10.5px] font-medium text-amber-900 dark:text-amber-200"
          >
            <span className="size-1.5 rounded-full bg-amber-500" />
            Out of date
          </span>
        ) : (
          <span className="text-[10.5px] text-muted-foreground">Up to date</span>
        )}
      </div>

      <div className="mt-1.5 grid grid-cols-2 gap-x-3 gap-y-2">
        <div className="min-w-0">
          <div className="text-[10.5px] text-muted-foreground">Output shape</div>
          <div className="truncate font-mono text-[13px] font-semibold tabular-nums" data-testid="summary-output-shape">
            {failure && failure.index >= 0 ? (
              <button
                type="button"
                data-testid="summary-error"
                onClick={() => onGoToLayer(failure.id)}
                className="font-sans text-[12px] font-medium text-destructive underline decoration-dotted underline-offset-2"
              >
                Stopped at layer {failure.index + 1}
              </button>
            ) : result ? (
              shapeStr(result.output)
            ) : (
              '—'
            )}
          </div>
        </div>

        <div className="min-w-0">
          <div className="text-[10.5px] text-muted-foreground">Trainable params</div>
          <div className="font-mono text-[13px] font-semibold tabular-nums" data-testid="summary-total-params">
            {result ? fmtCount(result.totalTrainable) : '—'}
          </div>
          {result && result.totalNonTrainable > 0 && (
            <div className="font-mono text-[10.5px] tabular-nums text-muted-foreground" data-testid="summary-non-trainable">
              + {fmtCount(result.totalNonTrainable)} non-trainable
              {nonTrainable.frozen > 0 && nonTrainable.buffers > 0
                ? ` (${fmtCount(nonTrainable.frozen)} frozen + ${fmtCount(nonTrainable.buffers)} buffers)`
                : nonTrainable.buffers > 0
                  ? ' (buffers)'
                  : ' (frozen)'}
            </div>
          )}
        </div>

        <div className="min-w-0">
          <div className="text-[10.5px] text-muted-foreground">Weights</div>
          <div
            className="font-mono text-[12.5px] font-medium tabular-nums"
            data-testid="summary-weights-memory"
            title={inference ? formatMBExact(inference.weights) : undefined}
          >
            {inference ? `${formatMB(inference.weights)} ${DTYPE_LABEL[dtype]}` : '—'}
          </div>
        </div>

        <div className="min-w-0">
          <div className="text-[10.5px] text-muted-foreground">Activations</div>
          <div
            className="font-mono text-[12.5px] font-medium tabular-nums"
            data-testid="summary-activations-memory"
            title={inference ? formatMBExact(inference.inferenceActivations) : undefined}
          >
            {inference ? formatMB(inference.inferenceActivations) : '—'}
          </div>
        </div>
      </div>

      {result && inference && (
        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-dashed border-border pt-1.5 text-[11px]">
          <button
            type="button"
            data-testid="memory-details-toggle"
            aria-expanded={detailsOpen}
            onClick={() => setDetailsOpen((v) => !v)}
            className="inline-flex cursor-pointer items-center gap-0.5 text-muted-foreground hover:text-foreground"
          >
            {detailsOpen ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
            Memory details
          </button>

          <button
            type="button"
            data-testid="training-toggle"
            aria-expanded={trainingOpen}
            onClick={() => setTrainingOpen((v) => !v)}
            className="inline-flex cursor-pointer items-center gap-0.5 text-muted-foreground hover:text-foreground"
          >
            {trainingOpen ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
            Training
          </button>
        </div>
      )}

      {detailsOpen && result && inference && <InferenceMemory result={result} inference={inference} nonTrainable={nonTrainable} />}

      <TrainingMemory result={result} open={trainingOpen} />
    </section>
  )
}
