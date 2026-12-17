import { memo, type Dispatch } from 'react'
import { Plus, X } from 'lucide-react'
import { fmt } from '@/engine'
import { DIM_NAMES, inputLabels, type Action, type ErrorMap } from './draft'

interface Props {
  input: string[]
  /** Type of the first layer: picks sensible dimension letters ((N, L) for an Embedding…). */
  firstLayerType?: string
  errors: ErrorMap['input']
  dispatch: Dispatch<Action>
}

export const InputEditor = memo(function InputEditor({ input, firstLayerType, errors, dispatch }: Props) {
  const labels = inputLabels(input.length, firstLayerType)
  const elems = input.reduce((acc, s) => acc * (Number.isInteger(Number(s)) && s.trim() !== '' ? Number(s) : NaN), 1)
  return (
    <section className="border-b-[1.5px] border-border p-3" data-testid="input-editor">
      <div className="mb-2 flex items-baseline justify-between">
        <h2 className="font-hand text-[17px] leading-none">Input tensor</h2>
        <span className="font-mono text-[11px] tabular-nums text-muted-foreground" data-testid="input-elements">
          {Number.isFinite(elems) ? `${fmt(elems)} elements` : '—'}
        </span>
      </div>
      <div className="flex flex-wrap items-end gap-1.5">
        {input.map((v, i) => (
          // index key is correct here: dims are positional, not reorderable
          <div key={i} className="group relative flex flex-col">
            <label htmlFor={`input-dim-${i}`} title={DIM_NAMES[labels[i]]} className="mb-0.5 font-mono text-[10.5px] font-semibold text-muted-foreground">
              {labels[i]}
            </label>
            <input
              id={`input-dim-${i}`}
              data-testid={`input-dim-${i}`}
              className="field w-16"
              aria-invalid={errors[i] ? true : undefined}
              title={errors[i]}
              value={v}
              inputMode="numeric"
              autoComplete="off"
              spellCheck={false}
              onChange={(e) => dispatch({ type: 'setInput', index: i, value: e.target.value })}
            />
            {i > 0 && input.length > 1 && (
              <button
                type="button"
                aria-label={`Remove dimension ${labels[i]}`}
                data-testid={`input-dim-remove-${i}`}
                className="absolute -right-1 -top-1 hidden size-3.5 items-center justify-center rounded-full border border-border bg-card text-muted-foreground hover:text-destructive group-focus-within:flex group-hover:flex"
                onClick={() => dispatch({ type: 'removeDim', index: i })}
              >
                <X className="size-2.5" />
              </button>
            )}
          </div>
        ))}
        <button type="button" className="btn-ghost size-[1.625rem]" data-testid="input-dim-add" onClick={() => dispatch({ type: 'addDim' })} aria-label="Add a dimension" title="Add a dimension">
          <Plus className="size-3.5" />
        </button>
      </div>
      <p className="mt-1.5 text-[11px] text-muted-foreground" data-testid="input-dims-legend">
        {labels.map((l, i) => (
          <span key={i}>
            {i > 0 && ' · '}
            <span className="font-mono font-semibold">{l}</span> {DIM_NAMES[l] ?? 'dimension'}
          </span>
        ))}
        {labels.includes('C') && ', channels first'}
      </p>
    </section>
  )
})
