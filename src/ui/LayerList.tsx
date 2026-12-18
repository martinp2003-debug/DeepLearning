import type { DraftLayer, Action, UndoPoint } from './draft/types'
import type { LayerResult, Framework } from '@/engine'
import { useEffect, type Dispatch } from 'react'
import type { LayerListActions } from './layer-list/useLayerListFocus'
import { LayerRow } from './layer-list/LayerRow'
import { Plus } from 'lucide-react'
import { AddLayerDialog } from './layer-list/AddLayerDialog'
import { guessRank } from './layerSearch'

/* ---------- list ---------- */
interface ListProps {
  layers: DraftLayer[]
  errors: Record<string, Record<string, string>>
  results: Map<string, LayerResult>
  stale: boolean
  framework: Framework
  /** Layer types that make the loaded model special. */
  keyBlocks: readonly string[]
  selectedId: string | null
  /** The one unfolded layer. */
  openId: string | null
  onToggle: (id: string) => void
  actions: LayerListActions
  dispatch: Dispatch<Action>
  onSelect: (id: string) => void
  undo?: UndoPoint
  inputRank: number
}

const UNDO_TEXT: Record<UndoPoint['label'], [text: string, title: string]> = {
  clear: ['Undo clear', 'Bring back the layers as they were before Clear'],
  reset: ['Undo reset', 'Bring back the network as it was before Reset'],
  delete: ['Undo delete', 'Bring back the deleted layer'],
  replace: ['Undo replace', 'Bring back the network you had before this one'],
  edits: ['Back to my edits', 'Return to the network you had before Undo'],
}

export function LayerList({ layers, errors, results, stale, framework, keyBlocks, selectedId, openId, onToggle, actions, dispatch, onSelect, undo, inputRank }: ListProps) {
  const { adding, setAdding, duplicate, remove, onKeyDown, openAdd, finalFocus, add } = actions
  const failed = layers.findIndex((l) => results.get(l.id)?.error)
  // A block selected in the 3D view or the table shows its row here, without moving a field being edited.
  useEffect(() => {
    const row = selectedId ? document.getElementById(`layer-row-${selectedId}`) : null
    if (row && !row.contains(document.activeElement)) row.scrollIntoView({ block: 'nearest' })
  }, [selectedId])
  return (
    <section className="p-3" data-testid="layer-list" onKeyDown={onKeyDown}>
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h2 className="font-hand text-[17px] leading-none">Layers</h2>
        <div className="flex items-baseline gap-3 text-[11px] text-muted-foreground">
          <span data-testid="layer-count">
            {layers.length} layer{layers.length === 1 ? '' : 's'}
          </span>
          <button
            type="button"
            data-testid="reset-architecture"
            title="Restore the architecture as it was loaded (preset or import)"
            className="underline decoration-dotted underline-offset-2 hover:text-foreground"
            onClick={() => dispatch({ type: 'reset' })}
          >
            Reset
          </button>
          <button
            type="button"
            data-testid="clear-layers"
            title="Remove every layer (keeps the input tensor)"
            className="underline decoration-dotted underline-offset-2 hover:text-foreground"
            onClick={() => dispatch({ type: 'clearLayers' })}
          >
            Clear
          </button>
          {undo && (
            <button
              type="button"
              data-testid="undo-reset"
              title={UNDO_TEXT[undo.label][1]}
              className="font-medium text-primary underline decoration-dotted underline-offset-2"
              onClick={() => dispatch({ type: 'undoReset' })}
            >
              {UNDO_TEXT[undo.label][0]}
            </button>
          )}
        </div>
      </div>
      {layers.length === 0 && (
        <p className="sketch border-dashed px-3 py-4 text-center text-muted-foreground shadow-none" data-testid="layers-empty">
          No layers yet. Add the first one below.
        </p>
      )}
      <div className="flex flex-col gap-1.5">
        {layers.map((l, i) => (
          <LayerRow
            key={l.id}
            layer={l}
            index={i}
            count={layers.length}
            errors={errors[l.id]}
            res={results.get(l.id)}
            blockedBy={failed >= 0 && failed < i ? failed + 1 : undefined}
            stale={stale}
            selected={selectedId === l.id}
            open={openId === l.id}
            onToggle={onToggle}
            framework={framework}
            keyBlocks={keyBlocks}
            dispatch={dispatch}
            onSelect={onSelect}
            onDuplicate={duplicate}
            onRemove={remove}
          />
        ))}
      </div>
      <button type="button" data-testid="add-layer" title="Add a layer (Shift+Enter in a layer field)" onClick={openAdd} className="btn mt-2 h-8 w-full justify-center border-dashed">
        <Plus className="size-3.5" /> Add a layer
      </button>
      <AddLayerDialog
        open={adding}
        onOpenChange={setAdding}
        rank={guessRank(inputRank, layers)}
        finalFocus={finalFocus}
        onAdd={add}
      />
    </section>
  )
}
