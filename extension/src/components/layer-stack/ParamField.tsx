import { Fragment, type Dispatch, memo } from 'react'
import type { LayerDef } from '@/engine'
import type { ExtensionAction } from '../../state/types'
import { helpFor } from '@/ui/glossary'

function breakable(name: string) {
  const parts = name.split('_')
  return parts.map((p, i) => (
    <Fragment key={i}>
      {p}
      {i < parts.length - 1 && (
        <>
          _<wbr />
        </>
      )}
    </Fragment>
  ))
}

/** List-valued params get two grid columns so `16, 32, 96, 256` never truncates. */
const WIDE_KEYS = new Set(['block_out_channels', 'attention_levels', 'hint_channels', 'shape'])

interface FieldProps {
  layerId: string
  layerType: string
  def: LayerDef['params'][number]
  value: string | boolean | undefined
  error?: string
  dispatch: Dispatch<ExtensionAction>
}

/** Module-level memoized input so typing never loses focus or caret position. */
export const ParamField = memo(function ParamField({ layerId, layerType, def, value, error, dispatch }: FieldProps) {
  const id = `param-${layerId}-${def.key}`
  const set = (v: string | boolean) => dispatch({ type: 'setParam', id: layerId, key: def.key, value: v })
  const help = helpFor(layerType, def)
  const wide = WIDE_KEYS.has(def.key) || (def.kind === 'ints' && typeof value === 'string' && value.length > 9)

  let control
  if (def.kind === 'bool') {
    control = (
      <span className="flex h-[1.625rem] items-center">
        <input
          id={id}
          data-testid={id}
          type="checkbox"
          title={help}
          className="size-3.5 accent-primary"
          checked={value === true || value === 'true'}
          onChange={(e) => set(e.target.checked)}
        />
      </span>
    )
  } else if (def.kind === 'enum') {
    control = (
      <select
        id={id}
        data-testid={id}
        title={error ?? help}
        className="field w-full"
        value={String(value ?? def.default)}
        aria-invalid={error ? true : undefined}
        onChange={(e) => set(e.target.value)}
      >
        {def.options?.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    )
  } else {
    control = (
      <input
        id={id}
        data-testid={id}
        className="field w-full"
        title={error ?? help}
        value={typeof value === 'string' ? value : ''}
        autoComplete="off"
        spellCheck={false}
        aria-invalid={error ? true : undefined}
        onChange={(e) => set(e.target.value)}
      />
    )
  }

  return (
    <div className={`flex min-w-0 flex-col ${wide ? 'col-span-2' : ''} ${def.kind === 'bool' ? 'justify-end' : ''}`}>
      <label
        htmlFor={id}
        title={help}
        className={`mb-0.5 block w-fit text-[10.5px] leading-tight text-muted-foreground ${
          help ? 'cursor-help underline decoration-border decoration-dotted underline-offset-2' : ''
        }`}
      >
        {breakable(def.label)}
      </label>
      {control}
    </div>
  )
})
