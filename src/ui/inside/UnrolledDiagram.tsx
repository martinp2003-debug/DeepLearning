import { memo, useMemo } from 'react'
import type { UnrolledRecurrent } from '@/engine'
import { CELL_COLOR, fillFor, softFill } from './kinds'
import { layoutUnrolled } from './layout'
import { roughLine, roughRect } from './sketchSvg'
import { SubText } from './GraphDiagram'

const MONO = 'var(--font-mono)'
const HAND = 'var(--font-hand)'

interface Props {
  info: UnrolledRecurrent
  scale: number
  selectedLayer: number | null
  onSelectLayer: (l: number) => void
}

export const UnrolledDiagram = memo(function UnrolledDiagram({ info, scale, selectedLayer, onSelectLayer }: Props) {
  const lay = useMemo(() => layoutUnrolled(info), [info])
  return (
    <svg width={lay.width * scale} height={lay.height * scale} viewBox={`0 0 ${lay.width} ${lay.height}`} role="group" aria-label="Unrolled recurrent network" data-testid="inside-unrolled" style={{ display: 'block' }}>
      {lay.columns.map((c, i) =>
        c.col.kind === 'step' ? (
          <SubText key={i} label={`t = ${c.col.t}`} x={c.x} y={16} size={14} />
        ) : (
          <text key={i} x={c.x} y={16} textAnchor="middle" fontFamily={HAND} fontSize={14} fill="var(--muted-foreground)">
            …
          </text>
        ),
      )}
      {lay.rows.map((r) => (
        <text key={r.label} x={12} y={r.y + 5} fontFamily={HAND} fontSize={14} fill="var(--muted-foreground)">
          {r.label}
        </text>
      ))}
      <g fill="none" strokeLinecap="round">
        {lay.arrows.map((a, i) => {
          const { d, head } = roughLine(a.from, a.to, `u${i}`)
          return (
            <g key={i} stroke={a.kind === 'time' || a.kind === 'gap' ? 'var(--inside-residual)' : 'var(--muted-foreground)'} strokeWidth={1.4}>
              <path d={d} strokeDasharray={a.kind === 'gap' ? '4 5' : undefined} />
              <path d={head} />
            </g>
          )
        })}
      </g>
      {lay.arrows.map((a, i) =>
        a.label ? (
          a.kind === 'up' ? (
            // Beside the arrow, just above the cell it leaves (the arrow is short).
            <SubText key={i} label={a.label} x={a.from.x + 5} y={a.from.y - 5} size={12.5} anchor="start" />
          ) : (
            <SubText key={i} label={a.label} x={(a.from.x + a.to.x) / 2} y={(a.from.y + a.to.y) / 2 - 6} size={12.5} />
          )
        ) : null,
      )}
      {lay.gaps.map((g, i) => (
        <text key={i} x={g.x} y={g.y + 6} textAnchor="middle" fontFamily={HAND} fontSize={20} fill="var(--muted-foreground)">
          …
        </text>
      ))}
      {lay.starts.map((s, i) => (
        <SubText key={i} label={s.label} x={s.x} y={s.y} size={11.5} anchor={s.anchor} />
      ))}
      {lay.boxes.map((b) => (
        <g key={b.id} data-testid={`unrolled-${b.id}`}>
          <rect x={b.x} y={b.y} width={b.w} height={b.h} rx={6} fill={fillFor(b.kind === 'concat' ? 'fixed' : 'tensor')} />
          <path d={roughRect(b.x, b.y, b.w, b.h, `ub:${b.id}`)} stroke="var(--foreground)" strokeWidth={1.3} fill="none" />
          <SubText label={b.label} x={b.x + b.w / 2} y={b.y + 17} size={14} />
          <text x={b.x + b.w / 2} y={b.y + 32} textAnchor="middle" fontFamily={MONO} fontSize={11} fill="var(--foreground)">
            {b.shape}
          </text>
        </g>
      ))}
      {lay.cells.map((c) => {
        const sel = selectedLayer === c.layer
        return (
          <g
            key={c.id}
            role="button"
            tabIndex={0}
            aria-label={`Layer ${c.layer}, ${c.dir}, step ${c.t}`}
            data-testid={`unrolled-cell-${c.id}`}
            className="cursor-pointer outline-none [&:focus-visible>.focus-ring]:opacity-100"
            onClick={() => onSelectLayer(c.layer)}
            onFocus={() => onSelectLayer(c.layer)}
          >
            <rect x={c.x} y={c.y} width={c.w} height={c.h} rx={6} fill={softFill(CELL_COLOR[c.dir])} />
            <path d={roughRect(c.x, c.y, c.w, c.h, `uc:${c.id}`)} stroke={sel ? 'var(--primary)' : 'var(--foreground)'} strokeWidth={sel ? 2.2 : 1.4} fill="none" />
            <rect className="focus-ring" x={c.x - 4} y={c.y - 4} width={c.w + 8} height={c.h + 8} rx={9} fill="none" stroke="var(--ring)" strokeWidth={2} opacity={0} />
            <text x={c.x + c.w / 2} y={c.y + 17} textAnchor="middle" fontFamily={HAND} fontSize={14} fill="var(--foreground)">
              {c.dir === 'forward' ? `${info.cell} →` : `← ${info.cell}`}
            </text>
            <text x={c.x + c.w / 2} y={c.y + 32} textAnchor="middle" fontFamily={MONO} fontSize={10.5} fill="var(--muted-foreground)">
              h ({info.batch}, {info.hiddenOut})
            </text>
          </g>
        )
      })}
    </svg>
  )
})
