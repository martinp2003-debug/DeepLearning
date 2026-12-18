import type { Dispatch } from 'react'
import { DTYPES, DTYPE_LABEL, type DType, type Framework } from '@/engine'
import type { ExtensionAction } from '../state'

const IS_MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)
const MOD = IS_MAC ? '⌘' : 'Ctrl'

interface Props {
  framework: Framework
  dtype: DType
  dirty: boolean
  dispatch: Dispatch<ExtensionAction>
}

export function ControlBar({ framework, dtype, dirty, dispatch }: Props) {
  return (
    <div className="sticky top-10 z-20 flex flex-wrap items-center gap-1.5 border-b-[1.5px] border-border bg-background/95 px-2.5 py-1.5 backdrop-blur-xs">
      <div
        role="radiogroup"
        aria-label="Framework"
        className="flex overflow-hidden rounded-[6px_8px_7px_9px] border-[1.5px] border-border bg-card"
      >
        {(['pytorch', 'keras'] as const).map((f) => (
          <button
            key={f}
            type="button"
            role="radio"
            aria-checked={framework === f}
            data-testid={`framework-${f}`}
            onClick={() => dispatch({ type: 'setFramework', framework: f })}
            className={`h-6.5 px-2 text-[11.5px] cursor-pointer ${
              framework === f ? 'bg-primary text-primary-foreground font-medium' : 'hover:bg-accent'
            }`}
          >
            {f === 'pytorch' ? 'PyTorch' : 'Keras'}
          </button>
        ))}
      </div>

      <select
        aria-label="Precision"
        data-testid="dtype-select"
        value={dtype}
        onChange={(e) => dispatch({ type: 'setDtype', dtype: e.target.value as DType })}
        className="field h-7 px-1.5 font-mono text-[11.5px]"
        title="Precision for weights and activations"
      >
        {DTYPES.map((d) => (
          <option key={d} value={d}>
            {DTYPE_LABEL[d]}
          </option>
        ))}
      </select>

      <div className="flex-1" />

      <button
        type="button"
        data-testid="calc-button"
        data-dirty={dirty || undefined}
        title={dirty ? `Compute shapes, parameters and memory (${MOD}+Enter)` : `Results are up to date (${MOD}+Enter)`}
        onClick={() => dispatch({ type: 'calculate' })}
        className="btn-primary calc-button h-7 gap-1.5 px-2.5 text-[12px] font-medium"
      >
        Calculate
        <kbd className="rounded border border-primary-foreground/40 px-1 font-mono text-[9.5px] opacity-85">
          {MOD}+↵
        </kbd>
      </button>
    </div>
  )
}
