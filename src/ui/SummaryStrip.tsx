import { DTYPES, DTYPE_LABEL, bytesFor, fmt, shapeStr, toMB, toMiB, type DType, type RunResult } from '@/engine'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { num } from './format'

interface Props {
  result: RunResult | null
  dtype: DType
  dirty: boolean
  onDtype: (dtype: DType) => void
}

const LABEL = 'font-hand text-[13px] leading-tight text-muted-foreground'

function Stat({ label, testid, children }: { label: string; testid?: string; children: React.ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col">
      <span className={LABEL}>{label}</span>
      <span className="truncate font-mono text-[13px] tabular-nums" data-testid={testid}>
        {children}
      </span>
    </div>
  )
}

export function SummaryStrip({ result, dtype, dirty, onDtype }: Props) {
  const params = result ? result.totalTrainable + result.totalNonTrainable : 0
  const act = result ? result.totalActivationElements + result.inputElements : 0
  const modelBytes = bytesFor(params, dtype)
  const actBytes = bytesFor(act, dtype)
  const both = (b: number) => `${num(toMB(b))} MB · ${num(toMiB(b))} MiB`
  return (
    <div className="flex flex-wrap items-center gap-x-8 gap-y-1 border-b-[1.5px] border-border bg-background px-3 py-2" data-testid="summary">
      <div className="flex min-w-0 flex-col">
        <span className={LABEL}>Output shape</span>
        <span className="truncate font-mono text-[15px] font-semibold tabular-nums" data-testid="summary-output-shape">
          {result ? shapeStr(result.output) : '—'}
        </span>
      </div>
      <div className="flex flex-col">
        <span className={LABEL}>Trainable params</span>
        <span className="font-mono text-[15px] font-semibold tabular-nums" data-testid="summary-total-params">
          {result ? fmt(result.totalTrainable) : '—'}
          {result && result.totalNonTrainable > 0 && (
            <span className="ml-2 text-[12px] font-normal text-muted-foreground" data-testid="summary-non-trainable">
              + {fmt(result.totalNonTrainable)} non-trainable
            </span>
          )}
        </span>
      </div>
      <Tooltip>
        <TooltipTrigger render={<div className="cursor-help underline decoration-border decoration-dotted underline-offset-4" data-testid="summary-memory-wrap" />}>
          <Stat label={`Model memory (${DTYPE_LABEL[dtype]})`} testid="summary-model-memory">
            {result ? both(modelBytes) : '—'}
          </Stat>
        </TooltipTrigger>
        <TooltipContent className="block max-w-none p-2">
          <table className="font-mono text-[11px] tabular-nums" data-testid="memory-table">
            <thead>
              <tr className="text-left text-muted-foreground">
                <th className="pr-3 font-normal">dtype</th>
                <th className="pr-3 text-right font-normal">model MB</th>
                <th className="pr-3 text-right font-normal">model MiB</th>
                <th className="pr-3 text-right font-normal">acts MB</th>
                <th className="text-right font-normal">acts MiB</th>
              </tr>
            </thead>
            <tbody>
              {DTYPES.map((d) => (
                <tr key={d} className={d === dtype ? 'font-semibold' : ''}>
                  <td className="pr-3">{DTYPE_LABEL[d]}</td>
                  <td className="pr-3 text-right">{num(toMB(bytesFor(params, d)))}</td>
                  <td className="pr-3 text-right">{num(toMiB(bytesFor(params, d)))}</td>
                  <td className="pr-3 text-right">{num(toMB(bytesFor(act, d)))}</td>
                  <td className="text-right">{num(toMiB(bytesFor(act, d)))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TooltipContent>
      </Tooltip>
      <Stat label="Activations (incl. input)" testid="summary-activation-memory">
        {result ? both(actBytes) : '—'}
      </Stat>
      <Stat label="Layers" testid="summary-layer-count">
        {result ? result.layers.length : '—'}
      </Stat>
      <label className="flex flex-col">
        <span className={LABEL}>Precision</span>
        <select
          aria-label="Precision used for the memory figures"
          data-testid="dtype-select"
          className="field h-6 w-[4.5rem] font-mono text-[12px]"
          value={dtype}
          onChange={(e) => onDtype(e.target.value as DType)}
        >
          {DTYPES.map((d) => (
            <option key={d} value={d}>
              {DTYPE_LABEL[d]}
            </option>
          ))}
        </select>
      </label>
      <div className="ml-auto flex items-center">
        {dirty && (
          <span data-testid="dirty-indicator" role="status" className="flex items-center gap-1.5 rounded-[6px_8px_7px_9px] border-[1.5px] border-amber-500/70 bg-amber-300/20 px-2 py-0.5 text-[12px] text-amber-900 dark:text-amber-200">
            <span className="size-2 rounded-full bg-amber-500" /> Not calculated yet: showing the last results
          </span>
        )}
      </div>
    </div>
  )
}
