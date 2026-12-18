import { memo, type Dispatch } from 'react'
import { Plus, X } from 'lucide-react'
import { DIM_NAMES, inputLabels, type ErrorMap, type ExtensionAction } from '../state'

interface Props {
  input: string[]
  firstLayerType?: string
  errors: ErrorMap['input']
  dispatch: Dispatch<ExtensionAction>
}

export const InputSection = memo(function InputSection({ input, firstLayerType, errors, dispatch }: Props) {
  const labels = inputLabels(input.length, firstLayerType)
  const errorMessages = Object.values(errors)

  return (
    <section className="border-b-[1.5px] border-border px-2.5 py-2.5" data-testid="input-editor">
      <div className="mb-1.5 flex items-baseline justify-between">
        <h2 className="font-hand text-[15px] leading-none">Input tensor</h2>
        <span className="font-mono text-[10.5px] text-muted-foreground">({labels.join(', ')})</span>
      </div>

      <div className="flex flex-wrap items-end gap-1.5">
        {input.map((v, i) => (
          <div key={i} className="group relative flex flex-col">
            <label
              htmlFor={`input-dim-${i}`}
              title={DIM_NAMES[labels[i]]}
              className="mb-0.5 font-mono text-[10px] font-semibold text-muted-foreground"
            >
              {labels[i]}
            </label>
            <input
              id={`input-dim-${i}`}
              data-testid={`input-dim-${i}`}
              className="field w-14"
              aria-invalid={errors[i] ? true : undefined}
              title={errors[i] ?? DIM_NAMES[labels[i]]}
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

        <button
          type="button"
          className="btn-ghost size-[1.625rem]"
          data-testid="input-dim-add"
          onClick={() => dispatch({ type: 'addDim' })}
          aria-label="Add a dimension"
          title="Add a dimension"
        >
          <Plus className="size-3.5" />
        </button>
      </div>

      {errorMessages.length > 0 && (
        <ul className="mt-1.5 space-y-0.5 text-[11px] text-destructive" data-testid="input-errors">
          {errorMessages.map((m) => (
            <li key={m}>{m}</li>
          ))}
        </ul>
      )}
    </section>
  )
})
