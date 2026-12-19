import { ChevronDown, ChevronUp } from 'lucide-react'
import type { RunResult } from '@/engine'
import { ROLES, styleOf } from '@/ui/palette'
import type { Theme } from '@/ui/theme'
import type { DemoState } from './frames'
import { DemoTheme } from './themeContext'
import { Transformation } from './Transformation'

/** Card docked in a corner of the 3D view: what the highlighted block does to the input. */
export function DemoCard({ demo, result, theme, keyBlocks, open, onOpenChange, room }: {
  demo: DemoState
  result: RunResult
  theme: Theme
  keyBlocks: readonly string[]
  open: boolean
  onOpenChange: (open: boolean) => void
  room: { width: number; height: number }
}) {
  const layer = demo.layerId ? result.layers.find((l) => l.id === demo.layerId) : undefined
  // Same colour as the block it talks about.
  const color = layer ? styleOf(layer.type, keyBlocks).color : demo.phase === 'forward' ? ROLES.tensor.color : ROLES.loss.color
  const Chevron = open ? ChevronUp : ChevronDown
  return (
    <DemoTheme value={theme}>
      <section className="sketch bg-card" style={{ width: open ? room.width : 'fit-content' }} data-testid="demo-card" aria-label={`Demo, ${demo.title}`}>
        <button type="button" className="flex w-full cursor-pointer items-center gap-2 px-2.5 py-1.5 text-left" aria-expanded={open} data-testid="demo-card-toggle" title={open ? 'Hide the picture' : 'Show what this step does'} onClick={() => onOpenChange(!open)}>
          <span className="size-3 shrink-0 rounded-[3px_4px_3px_5px] border border-black/40" style={{ background: color }} aria-hidden />
          <span className="min-w-0 flex-1 font-hand text-[15px] leading-tight">{demo.shortTitle ?? demo.title}</span>
          {/* A sub-step has a long name, and its shape is in the player too. */}
          {open && demo.shape && demo.partCount === 1 && <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">{demo.shape}</span>}
          <Chevron className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
        </button>
        {open && (
          <div key={demo.key} className="px-2.5 pb-2.5 motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-300">
            <Transformation frame={demo} result={result} keyBlocks={keyBlocks} maxHeight={room.height - 48} />
          </div>
        )}
      </section>
    </DemoTheme>
  )
}
