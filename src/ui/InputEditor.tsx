import { memo, type Dispatch } from 'react'
import { Plus, X } from 'lucide-react'
import { fmt } from '@/engine'
import { inputLabels, type Action, type ErrorMap } from './draft'

interface Props {
  input: string[]
  errors: ErrorMap['input']
  dispatch: Dispatch<Action>
}

export const InputEditor = memo(function InputEditor({ input, errors, dispatch }: Props) {
  const labels = inputLabels(input.length)
  const elems = input.reduce((acc, s) => acc * (Number.isInteger(Number(s)) && s.trim() !== '' ? Number(s) : NaN), 1)
  return (
    <section className="border-b-[1.5px] border-border p-3" data-testid="input-editor">
      <div className="mb-2 flex items-baseline justify-between">
        <h2 className="font-hand text-base leading-none">Input tensor</h2>
        <span className="font-mono text-[11px] tabular-nums text-muted-foreground" data-testid="input-elements">
          {Number.isFinite(elems) ? `${fmt(elems)} elements` : '—'}
        </span>
      </div>
      <div className="flex flex-wrap items-end gap-1.5">
        {input.map((v, i) => (
          // index key is correct here: dims are positional, not reorderable
          <div key={i} className="group relative flex flex-col">
            <label htmlFor={`input-dim-${i}`} className="mb-0.5 text-[10px] font-medium text-muted-foreground">
              {labels[i]}
              {i === 0 && <span className="ml-0.5 opacity-60">(batch)</span>}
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
        <button type="button" className="btn-ghost h-7 px-1.5" data-testid="input-dim-add" onClick={() => dispatch({ type: 'addDim' })} title="Add a dimension">
          <Plus className="size-3.5" />
        </button>
      </div>
    </section>
  )
})
