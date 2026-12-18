import { useState } from 'react'
import { Popover } from '@base-ui/react/popover'
import {
  BYTES_PER_ELEMENT, DTYPES, DTYPE_LABEL, estimateMemory, toMB, toMiB,
  type DType, type FloatDType, type MixedPrecision, type Optimizer, type RunResult,
} from '@/engine'
import { num } from './format'
import { Tex } from './Tex'

const OPTIMIZERS: Record<Optimizer, string> = {
  sgd: 'SGD', momentum: 'SGD + momentum', adam: 'Adam', adamw: 'AdamW',
}
const FLOATS = DTYPES.filter((d): d is FloatDType => d !== 'int8')
const MIXED = ['fp16', 'bf16'] as const
const FIELD = 'field h-7 text-[12px]'

type TrainingPrecision = FloatDType | `mixed-${MixedPrecision}`

interface Props {
  result: RunResult
  dtype: DType
  onDtype: (dtype: DType) => void
}

/** Element count times bytes per element: the only formulas that need a trailing "B" (bytes per element is a count, so the result is in bytes). */
function term(symbol: string, count: number, dtype: DType, copies?: number) {
  const grouped = String(count).replace(/\B(?=(\d{3})+(?!\d))/g, '\\,')
  const factors = copies === undefined ? [grouped] : [copies, grouped]
  return `${symbol}=${[...factors, BYTES_PER_ELEMENT[dtype]].join('\\cdot ')}\\ \\text{B}`
}

function amount(value: number) {
  return value > 0 && value < 0.005 ? '< 0.01' : num(value)
}

export function MemoryPanel({ result, dtype, onDtype }: Props) {
  const [training, setTraining] = useState(false)
  const [optimizer, setOptimizer] = useState<Optimizer>('adam')
  const [trainingPrecision, setTrainingPrecision] = useState<TrainingPrecision>('fp32')
  const mixedPrecision = training ? MIXED.find((d) => trainingPrecision === `mixed-${d}`) : undefined
  const workingDtype = training ? FLOATS.find((d) => d === trainingPrecision) : dtype
  const memory = estimateMemory(result, { dtype: workingDtype, optimizer, mixedPrecision })
  const trainable = result.totalTrainable
  const outputs = result.totalActivationElements
  const weights = ['Weights and buffers (W)', 'summary-model-memory', memory.weights,
    term('W', trainable + result.totalNonTrainable, memory.workingDtype)] as const
  const rows = training ? [
    weights,
    ...(mixedPrecision ? [['Full-precision copy of the weights (M)', 'memory-master', memory.masterWeights, term('M', trainable, 'fp32')] as const] : []),
    ['Gradients, one per trained weight (G)', 'memory-gradients', memory.gradients, term('G', trainable, memory.gradientDtype)] as const,
    [`Optimizer memory (O): ${memory.stateTensors} value${memory.stateTensors === 1 ? '' : 's'} per weight`, 'memory-optimizer-state', memory.optimizerState, term('O', trainable, memory.stateDtype, memory.stateTensors)] as const,
    ['Layer outputs kept for the backward pass (A)', 'summary-activation-memory', memory.savedActivations, term('A', outputs, memory.workingDtype)] as const,
    ['Training total', 'memory-total', memory.trainingTotal, mixedPrecision ? 'W+M+G+O+A' : 'W+G+O+A'] as const,
  ] : [
    weights,
    ['Input and layer outputs, called activations (A)', 'summary-activation-memory', memory.inferenceActivations,
      term('A', outputs + result.inputElements, memory.workingDtype)] as const,
    ['Inference total', 'memory-total', memory.inferenceTotal, 'W+A'] as const,
  ]

  return (
    <Popover.Root>
      <Popover.Trigger className="btn ml-auto" data-testid="summary-memory-wrap">Memory</Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner align="end" sideOffset={6} className="z-50">
          <Popover.Popup
            className="sketch-pop max-h-(--available-height) w-[28rem] max-w-[calc(100vw-2rem)] space-y-3 overflow-y-auto bg-popover p-3 text-popover-foreground"
            data-testid="memory-popover"
          >
            <Popover.Title className="text-sm font-medium">Memory estimate{result.ok ? '' : ' (partial)'}</Popover.Title>
            <div className="flex flex-wrap gap-3 text-[12px]">
              <label className="flex flex-col gap-0.5">
                Mode
                <select className={FIELD} value={training ? 'training' : 'inference'} onChange={(e) => setTraining(e.target.value === 'training')}>
                  <option value="inference">Inference</option>
                  <option value="training">Training</option>
                </select>
              </label>
              <label className="flex flex-col gap-0.5">
                Precision
                {training ? (
                  <select className={FIELD} value={trainingPrecision} onChange={(e) => setTrainingPrecision(e.target.value as TrainingPrecision)}>
                    {FLOATS.map((d) => <option key={d} value={d}>{DTYPE_LABEL[d]}</option>)}
                    {MIXED.map((d) => <option key={d} value={`mixed-${d}`}>Mixed {DTYPE_LABEL[d]}</option>)}
                  </select>
                ) : (
                  <select className={FIELD} data-testid="dtype-select" value={dtype} onChange={(e) => onDtype(e.target.value as DType)}>
                    {DTYPES.map((d) => <option key={d} value={d}>{DTYPE_LABEL[d]}</option>)}
                  </select>
                )}
              </label>
              {training && (
                <label className="flex flex-col gap-0.5">
                  Optimizer
                  <select className={FIELD} value={optimizer} onChange={(e) => setOptimizer(e.target.value as Optimizer)}>
                    {Object.entries(OPTIMIZERS).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
                  </select>
                </label>
              )}
            </div>
            <table className="w-full text-[12px]" data-testid="memory-table">
              <thead className="sr-only">
                <tr><th>Term</th><th>Size</th></tr>
              </thead>
              <tbody>
                {rows.map(([label, id, bytes, formula]) => (
                  <tr key={id} className={id === 'memory-total' ? 'border-t border-border font-medium' : ''}>
                    <th scope="row" className="py-1 text-left font-medium">
                      {label}
                      <div className="font-normal text-muted-foreground"><Tex tex={formula} /></div>
                    </th>
                    <td className="py-1 text-right font-mono tabular-nums" data-testid={id}>
                      {amount(toMB(bytes))} MB · {amount(toMiB(bytes))} MiB
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-[11px] text-muted-foreground">
              {training
                ? 'Training needs more memory than inference because the output of every layer is kept until the backward pass has used it, and the optimizer remembers past gradients (Adam keeps 2 values per weight, always in FP32). This is an estimate: real libraries may save more or fewer tensors.'
                : 'This is an upper estimate that adds up all layer outputs. A real run frees each output as soon as the next layer has used it, so its peak is usually lower.'}
              {mixedPrecision && ' Mixed precision computes in 16 bits to save time and activation memory, but keeps a 32-bit copy of the weights and gradients, because small updates would be lost in 16 bits.'}
            </p>
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  )
}
