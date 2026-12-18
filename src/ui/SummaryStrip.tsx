import { DTYPES, DTYPE_LABEL, bytesFor, fmt, shapeStr, toMB, toMiB, type DType, type RunResult } from '@/engine'
import { Popover } from '@base-ui/react/popover'
import { num } from './format'

interface Props {
  result: RunResult | null
  dtype: DType
  /** Select and show the layer that stopped the calculation. */
  onGoToLayer: (id: string) => void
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

export function SummaryStrip({ result, dtype, onGoToLayer, onDtype }: Props) {
  const failure = result?.errors[0]
  const partial = failure ? ' (partial)' : ''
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
      {result && (
        <Popover.Root>
          <Popover.Trigger className="btn ml-auto" data-testid="summary-memory-wrap">Memory</Popover.Trigger>
          <Popover.Portal>
            <Popover.Positioner align="end" sideOffset={6} className="z-50">
              <Popover.Popup className="sketch-pop max-w-[calc(100vw-2rem)] space-y-3 bg-popover p-3 text-popover-foreground" data-testid="memory-popover">
                <Popover.Title className="text-sm font-medium">Memory estimate{partial}</Popover.Title>
                <div className="flex flex-wrap gap-4">
                  <Stat label={`Model (${DTYPE_LABEL[dtype]})`} testid="summary-model-memory">{both(modelBytes)}</Stat>
                  <Stat label="Activations (including input)" testid="summary-activation-memory">{both(actBytes)}</Stat>
                  <label className="flex flex-col">
                    <span className={LABEL}>Precision</span>
                    <select
                      aria-label="Precision used for the memory figures"
                      data-testid="dtype-select"
                      className="field h-6 w-[4.5rem] font-mono text-[12px]"
                      value={dtype}
                      onChange={(e) => onDtype(e.target.value as DType)}
                    >
                      {DTYPES.map((d) => <option key={d} value={d}>{DTYPE_LABEL[d]}</option>)}
                    </select>
                  </label>
                </div>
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
                <p className="max-w-80 text-[11px] text-muted-foreground">Activations sum the input and each layer output. Peak and training memory depend on the execution strategy.</p>
              </Popover.Popup>
            </Popover.Positioner>
          </Popover.Portal>
        </Popover.Root>
      )}
    </div>
  )
}
