import type { DraftLayer, ExtensionAction } from '../state/types'
import type { LayerResult, Framework, DType } from '@/engine'
import { type Dispatch, useState } from 'react'
import { LayerCard } from './layer-stack/LayerCard'
import { Plus } from 'lucide-react'

interface StackProps {
  layers: DraftLayer[]
  errors: Record<string, Record<string, string>>
  results: Map<string, LayerResult>
  stale: boolean
  framework: Framework
  dtype: DType
  dispatch: Dispatch<ExtensionAction>
  onOpenAdd: () => void
}

export function LayerStack({
  layers,
  errors,
  results,
  stale,
  framework,
  dtype,
  dispatch,
  onOpenAdd,
}: StackProps) {
  const [collapsed, setCollapsed] = useState(false)
  const failedIndex = layers.findIndex((l) => results.get(l.id)?.error)

  return (
    <section className="px-2.5 py-2.5" data-testid="layer-list">
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <div className="flex items-baseline gap-1.5">
          <h2 className="font-hand text-[15px] leading-none">Layers</h2>
          <span className="font-mono text-[10.5px] text-muted-foreground" data-testid="layer-count">
            ({layers.length})
          </span>
        </div>

        <div className="flex items-baseline gap-2.5 text-[11px] text-muted-foreground">
          {layers.length > 0 && (
            <button
              type="button"
              data-testid="toggle-collapse-params"
              onClick={() => setCollapsed((v) => !v)}
              className="cursor-pointer underline decoration-dotted underline-offset-2 hover:text-foreground"
            >
              {collapsed ? 'Show parameters' : 'Hide parameters'}
            </button>
          )}
          <button
            type="button"
            data-testid="reset-architecture"
            onClick={() => dispatch({ type: 'reset' })}
            className="cursor-pointer underline decoration-dotted underline-offset-2 hover:text-foreground"
          >
            Reset
          </button>
          <button
            type="button"
            data-testid="clear-layers"
            onClick={() => dispatch({ type: 'clearLayers' })}
            className="cursor-pointer underline decoration-dotted underline-offset-2 hover:text-foreground"
          >
            Clear
          </button>
        </div>
      </div>

      {layers.length === 0 && (
        <p
          className="sketch border-dashed px-3 py-4 text-center text-[12px] text-muted-foreground shadow-none"
          data-testid="layers-empty"
        >
          No layers yet. Add one below or pick a model in <strong className="text-foreground">Presets</strong>.
        </p>
      )}

      <div className="flex flex-col gap-2">
        {layers.map((l, i) => (
          <LayerCard
            key={l.id}
            layer={l}
            index={i}
            count={layers.length}
            collapsed={collapsed}
            errors={errors[l.id]}
            res={results.get(l.id)}
            blockedBy={failedIndex >= 0 && failedIndex < i ? failedIndex + 1 : undefined}
            stale={stale}
            framework={framework}
            dtype={dtype}
            dispatch={dispatch}
          />
        ))}
      </div>

      <button
        type="button"
        data-testid="add-layer"
        onClick={onOpenAdd}
        className="btn mt-2.5 h-8 w-full justify-center border-dashed"
      >
        <Plus className="size-3.5" />
        Add a layer
      </button>
    </section>
  )
}
