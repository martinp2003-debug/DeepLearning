import { memo, type Dispatch } from 'react'
import { ChevronRight, Plus, X } from 'lucide-react'
import { DIM_NAMES, inputLabels, type Action, type ErrorMap } from './draft'

interface Props {
  input: string[]
  /** Type of the first layer: picks sensible dimension letters ((N, L) for an Embedding…). */
  firstLayerType?: string
  errors: ErrorMap['input']
  /** Unfolded: every dimension has its field. */
  open: boolean
  onToggle: () => void
  dispatch: Dispatch<Action>
}

export const InputEditor = memo(function InputEditor({ input, firstLayerType, errors, open, onToggle, dispatch }: Props) {
  const labels = inputLabels(input.length, firstLayerType)
  return (
    <section className="border-b-[1.5px] border-border p-3" data-testid="input-editor" data-card>
      <h2>
        <button type="button" aria-expanded={open} title={open ? 'Fold' : 'Edit the input size'} data-testid="input-toggle" className="flex w-full items-center gap-2 rounded text-left focus-visible:outline-2 focus-visible:outline-ring" onClick={onToggle}>
          <span className="shrink-0 font-hand text-[17px] leading-none">Input</span>
          {!open && <span className="ml-auto min-w-0 truncate font-mono text-[11px] tabular-nums text-muted-foreground">({input.join(', ')})</span>}
          <ChevronRight aria-hidden className={`size-3 shrink-0 text-muted-foreground transition-transform ${open ? 'ml-auto rotate-90' : ''}`} />
        </button>
      </h2>
      {open && <div className="mt-2 flex flex-wrap items-end gap-1.5">
        {input.map((v, i) => (
          // index key is correct here: dims are positional, not reorderable
          <div key={i} className="group relative flex flex-col">
            <label htmlFor={`input-dim-${i}`} title={DIM_NAMES[labels[i]]} className="mb-0.5 font-mono text-[10.5px] font-semibold text-muted-foreground">
              {labels[i]}
            </label>
            <input
              id={`input-dim-${i}`}
              data-testid={`input-dim-${i}`}
              className="field w-12"
              aria-invalid={errors[i] ? true : undefined}
              aria-description={DIM_NAMES[labels[i]]}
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
      </div>}
    </section>
  )
})
