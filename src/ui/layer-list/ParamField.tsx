import type { LayerDef } from '@/engine'
import { type Dispatch, memo, Fragment } from 'react'
import type { Action } from '../draft/types'
import { helpFor } from '../glossary'
import { Tooltip, TooltipTrigger, TooltipContent } from '@/components/ui/tooltip'

/* ---------- one param field ---------- */
interface FieldProps {
  layerId: string
  layerType: string
  def: LayerDef['params'][number]
  value: string | boolean | undefined
  error?: string
  dispatch: Dispatch<Action>
}

/** Defined at module level (never inside render) so inputs keep identity, focus and caret. */
export const ParamField = memo(function ParamField({ layerId, layerType, def, value, error, dispatch }: FieldProps) {
  const id = `param-${layerId}-${def.key}`
  const set = (v: string | boolean) => dispatch({ type: 'setParam', id: layerId, key: def.key, value: v })
  const help = helpFor(layerType, def)
  const label = (
    <label htmlFor={id} className={`mb-0.5 block w-fit text-[11px] leading-tight text-muted-foreground ${help ? 'cursor-help hover:text-foreground hover:underline hover:decoration-dotted hover:underline-offset-2' : ''}`}>
      {breakable(def.label)}
    </label>
  )
  let control
  if (def.kind === 'bool') {
    control = (
      <span className="flex h-[1.625rem] items-center">
        <input
          id={id}
          data-testid={id}
          type="checkbox"
          aria-description={help}
          className="size-4 accent-primary"
          checked={value === true || value === 'true'}
          onChange={(e) => set(e.target.checked)}
        />
      </span>
    )
  } else if (def.kind === 'enum') {
    control = (
      <select id={id} data-testid={id} aria-description={help} className="field w-full" value={String(value ?? def.default)} onChange={(e) => set(e.target.value)} aria-invalid={error ? true : undefined}>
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
        aria-description={help}
        value={typeof value === 'string' ? value : ''}
        autoComplete="off"
        spellCheck={false}
        aria-invalid={error ? true : undefined}
        title={error}
        onChange={(e) => set(e.target.value)}
      />
    )
  }
  const wrap = (
    // Long lists (320, 640, 1280, 1280) span both columns; the control sits on the row's bottom edge.
    <div className={`flex min-w-0 flex-col justify-end ${Array.isArray(def.default) && def.default.length > 2 ? 'col-span-2' : ''}`}>
      {help ? (
        <Tooltip>
          <TooltipTrigger render={<span className="block" />}>{label}</TooltipTrigger>
          <TooltipContent>{help}</TooltipContent>
        </Tooltip>
      ) : (
        label
      )}
      {control}
    </div>
  )
  return wrap
})

/** Lets long kwarg names (dim_feedforward) wrap after an underscore instead of being cut. */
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
