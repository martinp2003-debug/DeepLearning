import { type Optimizer, DTYPES, type FloatDType, type MixedPrecision, type DType, BYTES_PER_ELEMENT, type RunResult, estimateMemory, DTYPE_LABEL } from '@/engine'
import { fmtCount, formatMBExact, formatMB, formatMiB } from '../../format/numbers'
import { useState } from 'react'

const OPTIMIZERS: Record<Optimizer, string> = {
  sgd: 'SGD',
  momentum: 'SGD + momentum',
  adam: 'Adam',
  adamw: 'AdamW',
}

const FLOATS = DTYPES.filter((d): d is FloatDType => d !== 'int8')

const MIXED = ['fp16', 'bf16'] as const

type TrainingPrecision = FloatDType | `mixed-${MixedPrecision}`

function byteFormula(count: number, dtype: DType, copies?: number): string {
  const b = BYTES_PER_ELEMENT[dtype]
  return copies === undefined ? `${fmtCount(count)} × ${b} B` : `${copies} × ${fmtCount(count)} × ${b} B`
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

export function TrainingMemory({ result, open }: { result: RunResult | null; open: boolean }) {
  const [optimizer, setOptimizer] = useState<Optimizer>('adam')
  const [trainingPrecision, setTrainingPrecision] = useState<TrainingPrecision>('fp32')

  const mixedPrecision = MIXED.find((d) => trainingPrecision === `mixed-${d}`)
  const trainingWorking = FLOATS.find((d) => d === trainingPrecision) ?? 'fp32'
  const training = result
    ? estimateMemory(result, { dtype: trainingWorking, optimizer, mixedPrecision })
    : null

  if (!open || !result || !training) return null
  return (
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
  )
}
