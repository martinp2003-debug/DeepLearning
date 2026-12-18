import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useState, useRef, useMemo, type KeyboardEvent, Fragment } from 'react'
import { searchLayers } from '../layerSearch'
import { listLayerDefs } from '@/engine'
import { Search } from 'lucide-react'
import { categoryOf, categoryKey } from '../categories'

/* ---------- add-layer dialog ---------- */
interface AddProps {
  open: boolean
  onOpenChange: (o: boolean) => void
  onAdd: (type: string) => void
  /** Rank of the tensor the new layer will receive: orders the suggestions. */
  rank: number
  /** Element focused once the dialog is closed. */
  finalFocus: () => HTMLElement | null
}

export function AddLayerDialog({ open, onOpenChange, onAdd, rank, finalFocus }: AddProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="gap-2 p-3 sm:max-w-md" data-testid="add-layer-dialog" finalFocus={finalFocus}>
        <DialogHeader>
          <DialogTitle className="font-hand text-lg font-normal">Add a layer</DialogTitle>
        </DialogHeader>
        {/* Mounted only while open, so every opening starts from an empty search. */}
        {open && <LayerPicker onAdd={onAdd} rank={rank} />}
      </DialogContent>
    </Dialog>
  )
}

function LayerPicker({ onAdd, rank }: Pick<AddProps, 'onAdd' | 'rank'>) {
  const [q, setQ] = useState('')
  const [active, setActive] = useState(0)
  const list = useRef<HTMLDivElement>(null)
  const matches = useMemo(() => searchLayers(listLayerDefs(), q, rank), [q, rank])
  const current = matches[Math.min(active, matches.length - 1)]

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.metaKey || e.ctrlKey) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      const next = (active + (e.key === 'ArrowDown' ? 1 : -1) + matches.length) % (matches.length || 1)
      setActive(next)
      // After the render: the active row grows to show its full description.
      requestAnimationFrame(() => list.current?.querySelectorAll('[role="option"]')[next]?.scrollIntoView({ block: 'nearest' }))
    } else if (e.key === 'Enter' && current) {
      e.preventDefault()
      e.stopPropagation()
      onAdd(current.type)
    }
  }
  return (
    <>
      <div className="relative">
        <Search className="pointer-events-none absolute left-2 top-1.5 size-3.5 text-muted-foreground" />
        <input
          autoFocus
          role="combobox"
          aria-expanded
          aria-controls="add-layer-list"
          aria-activedescendant={current ? `add-option-${current.type}` : undefined}
          aria-label="Search a layer"
          data-testid="add-layer-search"
          className="field w-full pl-7"
          placeholder="Search (Conv, LSTM, Dense…)"
          autoComplete="off"
          spellCheck={false}
          value={q}
          onChange={(e) => {
            setQ(e.target.value)
            setActive(0)
          }}
          onKeyDown={onKeyDown}
        />
      </div>
      <div ref={list} id="add-layer-list" role="listbox" aria-label="Layers" className="max-h-[50vh] overflow-y-auto">
        {matches.length === 0 && <p className="p-2 text-muted-foreground">No layer matches “{q.trim()}”. Try Conv, Pool, Linear, LSTM or Attention.</p>}
        {matches.map((d, i) => {
          const cat = categoryOf(d.type)
          const heading = !q.trim() && (i === 0 || categoryKey(matches[i - 1].type) !== categoryKey(d.type))
          return (
            <Fragment key={d.type}>
              {heading && <div className="sticky top-0 bg-popover pt-1.5 pb-0.5 font-hand text-[13px] text-muted-foreground">{cat.label}</div>}
              <button
                type="button"
                role="option"
                id={`add-option-${d.type}`}
                tabIndex={-1}
                aria-selected={d === current}
                data-testid={`add-${d.type}`}
                onClick={() => onAdd(d.type)}
                onMouseMove={() => setActive(i)}
                className={`flex w-full items-baseline gap-2 rounded px-1.5 py-1 text-left ${d === current ? 'bg-accent' : ''}`}
              >
                <span className="size-2.5 shrink-0 rounded-sm border border-black/30" style={{ background: cat.color }} />
                <span className="shrink-0 font-mono text-[12px] font-medium">{d.type}</span>
                <span className={`min-w-0 leading-snug ${d === current ? '' : 'line-clamp-2'} text-[11px] text-muted-foreground`}>{d.description}</span>
                {d === current && <kbd className="ml-auto shrink-0 font-mono text-[11px] text-muted-foreground">↵</kbd>}
              </button>
            </Fragment>
          )
        })}
      </div>
    </>
  )
}
