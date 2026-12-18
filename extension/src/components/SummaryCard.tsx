import { useState } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'
import {
  BYTES_PER_ELEMENT,
  DTYPES,
  DTYPE_LABEL,
  estimateMemory,
  shapeStr,
  type DType,
  type FloatDType,
  type MixedPrecision,
  type Optimizer,
  type RunResult,
} from '@/engine'
import { fmtCount, formatMB, formatMBExact, formatMiB, splitNonTrainable } from '../format'

const OPTIMIZERS: Record<Optimizer, string> = {
  sgd: 'SGD',
  momentum: 'SGD + momentum',
  adam: 'Adam',
  adamw: 'AdamW',
}

const FLOATS = DTYPES.filter((d): d is FloatDType => d !== 'int8')
const MIXED = ['fp16', 'bf16'] as const
type TrainingPrecision = FloatDType | `mixed-${MixedPrecision}`

interface Props {
  result: RunResult | null
  dtype: DType
  dirty: boolean
  onGoToLayer: (id: string) => void
}

function byteFormula(count: number, dtype: DType, copies?: number): string {
  const b = BYTES_PER_ELEMENT[dtype]
  return copies === undefined ? `${fmtCount(count)} × ${b} B` : `${copies} × ${fmtCount(count)} × ${b} B`
}

export function SummaryCard({ result, dtype, dirty, onGoToLayer }: Props) {
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [trainingOpen, setTrainingOpen] = useState(false)
  const [optimizer, setOptimizer] = useState<Optimizer>('adam')
  const [trainingPrecision, setTrainingPrecision] = useState<TrainingPrecision>('fp32')

  const failure = result?.errors[0]
  const partial = failure ? ' (partial)' : ''
  const nonTrainable = splitNonTrainable(result?.layers.flatMap((l) => l.params) ?? [])
  const inference = result ? estimateMemory(result, { dtype }) : null

  const mixedPrecision = MIXED.find((d) => trainingPrecision === `mixed-${d}`)
  const trainingWorking = FLOATS.find((d) => d === trainingPrecision) ?? 'fp32'
  const training = result
    ? estimateMemory(result, { dtype: trainingWorking, optimizer, mixedPrecision })
    : null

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

      {detailsOpen && result && inference && (
        <div
          data-testid="memory-details-panel"
          className="mt-2 space-y-1.5 rounded-[5px_7px_6px_8px] border border-border/80 bg-muted/40 p-2 text-[11.5px]"
        >
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-muted-foreground" title="Buffers are stored values that are not trained, such as the running averages of BatchNorm.">Weights and buffers</span>
            <span className="font-mono whitespace-nowrap tabular-nums" data-testid="memory-weights-mib" title={formatMBExact(inference.weights)}>
              {formatMB(inference.weights)} · {formatMiB(inference.weights)}
            </span>
          </div>
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-muted-foreground">Input and layer outputs</span>
            <span className="font-mono whitespace-nowrap tabular-nums" data-testid="memory-activations-mib" title={formatMBExact(inference.inferenceActivations)}>
              {formatMB(inference.inferenceActivations)} · {formatMiB(inference.inferenceActivations)}
            </span>
          </div>
          <div className="flex items-baseline justify-between gap-2 border-t border-border/70 pt-1 font-medium">
            <span>Inference total</span>
            <span className="font-mono whitespace-nowrap tabular-nums" data-testid="memory-inference-total" title={formatMBExact(inference.inferenceTotal)}>
              {formatMB(inference.inferenceTotal)} · {formatMiB(inference.inferenceTotal)}
            </span>
          </div>
          <div className="flex items-baseline justify-between gap-2 text-[10.5px] text-muted-foreground">
            <span>Weights / Biases</span>
            <span className="font-mono tabular-nums">
              {fmtCount(result.totalWeights)} weights + {fmtCount(result.totalBiases)} biases
              {nonTrainable.frozen > 0 ? ` + ${fmtCount(nonTrainable.frozen)} frozen` : ''}
              {nonTrainable.buffers > 0 ? ` + ${fmtCount(nonTrainable.buffers)} buffers` : ''}
            </span>
          </div>
        </div>
      )}

      {trainingOpen && result && training && (
        <div
          data-testid="training-panel"
          className="mt-2 space-y-2 rounded-[5px_7px_6px_8px] border border-border/80 bg-muted/40 p-2 text-[11.5px]"
        >
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-0.5 text-[10.5px] text-muted-foreground">
              Optimizer
              <select
                data-testid="training-optimizer-select"
                className="field h-6.5 w-full text-[11px]"
                value={optimizer}
                onChange={(e) => setOptimizer(e.target.value as Optimizer)}
              >
                {Object.entries(OPTIMIZERS).map(([id, label]) => (
                  <option key={id} value={id}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex flex-col gap-0.5 text-[10.5px] text-muted-foreground">
              Precision
              <select
                data-testid="training-precision-select"
                className="field h-6.5 w-full text-[11px]"
                value={trainingPrecision}
                onChange={(e) => setTrainingPrecision(e.target.value as TrainingPrecision)}
              >
                {FLOATS.map((d) => (
                  <option key={d} value={d}>
                    {DTYPE_LABEL[d]}
                  </option>
                ))}
                {MIXED.map((d) => (
                  <option key={d} value={`mixed-${d}`}>
                    Mixed {DTYPE_LABEL[d]}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="space-y-1">
            <TrainingRow
              label="Weights and buffers"
              formula={byteFormula(result.totalTrainable + result.totalNonTrainable, training.workingDtype)}
              bytes={training.weights}
              testid="training-weights"
            />
            {mixedPrecision && (
              <TrainingRow
                label="Full-precision copy of the weights (FP32)"
                formula={byteFormula(result.totalTrainable, 'fp32')}
                bytes={training.masterWeights}
                testid="training-master"
              />
            )}
            <TrainingRow
              label="Gradients"
              formula={byteFormula(result.totalTrainable, training.gradientDtype)}
              bytes={training.gradients}
              testid="training-gradients"
            />
            <TrainingRow
              label={`Optimizer memory (${training.stateTensors} per weight)`}
              formula={byteFormula(result.totalTrainable, training.stateDtype, training.stateTensors)}
              bytes={training.optimizerState}
              testid="training-optimizer"
            />
            <TrainingRow
              label="Outputs kept for the backward pass"
              formula={byteFormula(result.totalActivationElements, training.workingDtype)}
              bytes={training.savedActivations}
              testid="training-activations"
            />
            <div className="flex items-baseline justify-between gap-2 border-t border-border/70 pt-1 font-medium">
              <span>Training total</span>
              <span className="font-mono tabular-nums" data-testid="training-total">
                <span title={formatMBExact(training.trainingTotal)}>{formatMB(training.trainingTotal)}</span> · {formatMiB(training.trainingTotal)}
              </span>
            </div>
          </div>

          <p className="text-[10.5px] leading-snug text-muted-foreground">
            Training keeps the output of every layer until the backward pass has used it, and the optimizer remembers past gradients in FP32. This is an estimate.
            {mixedPrecision ? ' Mixed precision computes in 16 bits, but keeps a 32-bit copy of the weights and gradients so that small updates are not lost.' : ''}
          </p>
        </div>
      )}
    </section>
  )
}

function TrainingRow({
  label,
  formula,
  bytes,
  testid,
}: {
  label: string
  formula: string
  bytes: number
  testid: string
}) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <div className="min-w-0">
        <div className="text-foreground">{label}</div>
        <div className="font-mono text-[10px] text-muted-foreground">{formula}</div>
      </div>
      <div className="shrink-0 text-right font-mono tabular-nums" data-testid={testid}>
        <div title={formatMBExact(bytes)}>{formatMB(bytes)}</div>
        <div className="text-[10px] text-muted-foreground">{formatMiB(bytes)}</div>
      </div>
    </div>
  )
}
