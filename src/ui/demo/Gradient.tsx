import { useMemo } from 'react'
import type { RunResult } from '@/engine'
import { MARKS, ROLES, styleOf } from '@/ui/palette'

/** Parameter counts in reverse layer order, beside the schematic update rule. */
export function Gradient({ result, keyBlocks }: { result: RunResult; keyBlocks?: readonly string[] }) {
  const learning = useMemo(() => result.layers.filter((l) => l.trainable > 0).reverse(), [result])
  const shown = learning.length > 6 ? [...learning.slice(0, 3), null, ...learning.slice(-2)] : learning
  const most = Math.max(...learning.map((l) => l.trainable), 1)
  return (
    <div className="w-full" data-testid="demo-gradient">
      <p className="mb-1 flex items-center gap-1.5 font-hand text-[13px]">
        <span style={{ color: MARKS.pink }}>∂Loss →</span> new weights = weights − learning rate × gradient
      </p>
      <ol className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1 text-[12px]">
        {shown.map((l, i) => l ? (
          <li key={l.id} className="contents">
            <span className="rounded-[4px_5px_4px_6px] border border-black/20 px-1 text-[11px] leading-4 text-[#1e1e1e]" style={{ background: styleOf(l.type, keyBlocks).color }}>{l.index + 1} · {l.type}</span>
            {/* Square root: a layer with 1 % of the weights still shows. */}
            <span className="h-2 rounded-[2px_3px_2px_3px]" style={{ width: `${Math.max(3, 100 * Math.sqrt(l.trainable / most))}%`, background: ROLES.loss.color }} />
            <span className="text-right font-mono text-[11px] tabular-nums">{l.trainable.toLocaleString('en-US')}</span>
          </li>
        ) : <li key={`gap${i}`} className="col-span-3 text-center text-[11px] leading-none text-muted-foreground">… {learning.length - 5} more blocks with weights …</li>)}
      </ol>
      <p className="mt-1.5 text-center font-mono text-[11px] text-muted-foreground">Trainable parameters per layer · output first</p>
      <p className="text-center text-[11px] text-muted-foreground">The wave shows layer-level gradient flow. Larger pulses mark trainable layers.</p>
    </div>
  )
}
