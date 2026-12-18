import { type RunResult, type estimateMemory } from '@/engine'
import { type NonTrainableSplit, formatMBExact, formatMB, formatMiB, fmtCount } from '../../format/numbers'

export function InferenceMemory({ result, inference, nonTrainable }: {
  result: RunResult
  inference: ReturnType<typeof estimateMemory>
  nonTrainable: NonTrainableSplit
}) {
  return (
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
  )
}
