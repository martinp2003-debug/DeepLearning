import { memo, useMemo, type KeyboardEvent } from 'react'
import type { InternalGraph, InternalNode } from '@/engine'
import { roleOfNode } from '../palette'
import { fillFor } from './kinds'
import { isLocked } from './diffusion'
import { SLICE_OFFSET, inputSourceText, layoutGraph, paramText, shapesText, type GraphLayout } from './layout'
import { spatialBoxes } from './layout-vision'
import { roughEdge, roughRect } from './sketchSvg'
import { subscriptRuns } from './text'

const HAND = 'var(--font-hand)'
const MONO = 'var(--font-mono)'

function SpatialMark({ node, x, y }: { node: InternalNode; x: number; y: number }) {
  if (!node.spatial) return null
  const size = 42
  const cells = node.spatial.kind === 'grid' ? Math.min(node.spatial.size, 16) : 5
  const lines = Array.from({ length: cells - 1 }, (_, i) => (i + 1) * size / cells)
  return (
    <g transform={`translate(${x - size / 2},${y})`} fill="none" stroke="var(--foreground)" data-vision-mark={node.spatial.kind}>
      <rect width={size} height={size} strokeOpacity={0.45} />
      {lines.map((p) => <path key={p} d={`M${p},0V${size} M0,${p}H${size}`} strokeOpacity={0.35} />)}
      {spatialBoxes(node.spatial).map((b, i) => <rect key={i} x={b.x * size} y={b.y * size} width={b.w * size} height={b.h * size} strokeWidth={1.2} />)}
    </g>
  )
}

/** SVG text with subscripts and superscripts drawn as smaller, shifted runs. */
export function SubText({ label, x, y, size, anchor = 'middle', weight, fill }: { label: string; x: number; y: number; size: number; anchor?: 'middle' | 'start' | 'end'; weight?: number; fill?: string }) {
  const runs = subscriptRuns(label)
  let shift = 0
  return (
    <text x={x} y={y} textAnchor={anchor} fontFamily={HAND} fontSize={size} fill={fill ?? 'var(--foreground)'} fontWeight={weight}>
      {runs.map((r, i) => {
        const target = r.sub ? size * 0.28 : r.sup ? -size * 0.32 : 0
        const dy = target - shift
        shift = target
        return (
          <tspan key={i} dy={dy || undefined} fontSize={r.sub || r.sup ? size * 0.72 : undefined}>
            {r.text}
          </tspan>
        )
      })}
    </text>
  )
}

interface Props {
  graph: InternalGraph
  /** Scale applied to the layout (fit to the container). */
  scale: number
  selectedId: string | null
  accentId?: string
  onSelect: (id: string) => void
  onHover: (id: string | null) => void
  /** Click on the empty diagram background. */
  onBackground?: () => void
  onOpen: (node: InternalNode) => void
  layout?: GraphLayout
}

export const GraphDiagram = memo(function GraphDiagram({ graph, scale, selectedId, accentId, onSelect, onHover, onBackground, onOpen, layout: given }: Props) {
  const layout = useMemo(() => given ?? layoutGraph(graph), [graph, given])
  const byId = useMemo(() => new Map(graph.nodes.map((n) => [n.id, n])), [graph])
  // Skip counts everywhere; the hand-placed vision layouts also name their other edges ("crop + concat").
  const edgeLabels = useMemo(() => new Map(
    graph.edges.filter((e) => e.label && (layout.compact || /^(?:\d+ )?skips?$/.test(e.label))).map((e) => [`${e.from}>${e.to}`, e.label]),
  ), [graph, layout.compact])
  const onKey = (e: KeyboardEvent, n: InternalNode) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      if (n.detail && (e.key === 'Enter' || selectedId === n.id)) onOpen(n)
      else onSelect(n.id)
    }
  }
  return (
    <svg
      width={layout.width * scale}
      height={layout.height * scale}
      viewBox={`0 0 ${layout.width} ${layout.height}`}
      role="group"
      aria-label={`${graph.title}: flow diagram`}
      data-testid={`inside-graph-${graph.id}`}
      onClick={onBackground}
      style={{ display: 'block', overflow: 'visible', marginInline: layout.compact ? 'auto' : undefined }}
    >
      <g fill="none" strokeLinecap="round" strokeLinejoin="round">
        {layout.edges.map((e, i) => {
          const { d, head } = roughEdge(e.points, `${graph.id}:${e.from}>${e.to}:${i}`, e.vertical ?? layout.dir === 'TB')
          const active = selectedId !== null && (e.from === selectedId || e.to === selectedId)
          const color = e.kind === 'residual' ? 'var(--inside-residual)' : active ? 'var(--primary)' : 'var(--muted-foreground)'
          const label = edgeLabels.get(`${e.from}>${e.to}`)
          const a = e.points[0]
          const b = e.points.at(-1)!
          const labelAt = e.labelAt ?? { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 5 }
          return (
            <g key={i} stroke={color} strokeWidth={active ? 2 : 1.4} data-edge={`${e.from}>${e.to}`}>
              <path d={d} strokeDasharray={e.kind === 'state' ? '5 4' : e.kind === 'residual' ? '9 4' : undefined} />
              <path d={head} />
              {label && (
                <text x={labelAt.x} y={labelAt.y} textAnchor="middle" fontFamily={HAND} fontSize={15}
                  fill="var(--foreground)" stroke="var(--card)" strokeWidth={5} paintOrder="stroke">
                  {label}
                </text>
              )}
            </g>
          )
        })}
      </g>
      {layout.nodes.map((b) => {
        const n = byId.get(b.id)!
        const sel = n.id === selectedId
        const accent = n.id === accentId
        const slices = (n.heads ?? n.channelGroups ?? 1) > 1 ? SLICE_OFFSET : 0
        const x = b.x + 2 * slices
        const y = b.y
        const w = b.w - 2 * slices
        const h = b.h - 2 * slices
        const pt = paramText(n)
        const src = inputSourceText(n)
        const shape = shapesText(n.shapes)
        const fill = fillFor(isLocked(n.id) ? 'tensor' : roleOfNode(n))
        return (
          <g
            key={n.id}
            role="button"
            tabIndex={0}
            data-testid={`inside-node-${n.id}`}
            aria-pressed={sel}
            aria-label={`${n.label}, output ${shape}${src ? `, ${src}` : ''}${pt ? `, ${pt.replace('θ', 'parameters')}` : ''}${n.detail ? ', press Enter to open' : ''}`}
            className="cursor-pointer outline-none [&:focus-visible>.focus-ring]:opacity-100"
            onClick={(e) => {
              e.stopPropagation()
              onSelect(n.id)
            }}
            onDoubleClick={() => n.detail && onOpen(n)}
            onKeyDown={(e) => onKey(e, n)}
            onMouseEnter={() => onHover(n.id)}
            onMouseLeave={() => onHover(null)}
            onFocus={() => onSelect(n.id)}
          >
            <title>{n.detail ? `${n.label}: double-click to open` : n.label}</title>
            {slices > 0 &&
              [2, 1].map((k) => (
                <g key={k}>
                  <rect x={x - k * slices} y={y + k * slices} width={w} height={h} rx={6} fill={fill} opacity={0.75} />
                  <path d={roughRect(x - k * slices, y + k * slices, w, h, `${graph.id}:${n.id}:s${k}`, 1)} stroke="var(--foreground)" strokeOpacity={0.45} strokeWidth={1.1} fill="none" />
                </g>
              ))}
            <rect x={x} y={y} width={w} height={h} rx={6} fill={fill} />
            <path d={roughRect(x, y, w, h, `${graph.id}:${n.id}`)} stroke={sel || accent ? 'var(--primary)' : 'var(--foreground)'} strokeWidth={sel ? 2.4 : accent ? 2.2 : n.kind === 'block' ? 2 : 1.4} fill="none" />
            <rect className="focus-ring" x={x - 4} y={y - 4} width={w + 8} height={h + 8} rx={9} fill="none" stroke="var(--ring)" strokeWidth={2} opacity={0} />
            <SubText label={n.label} x={x + w / 2} y={y + 21} size={15} weight={accent ? 700 : undefined} fill={accent ? 'var(--primary)' : undefined} />
            <text x={x + w / 2} y={y + 38} textAnchor="middle" fontFamily={MONO} fontSize={11.5} fill="var(--foreground)" style={{ fontVariantNumeric: 'tabular-nums' }}>
              {shape}
            </text>
            {n.channelGroups && (
              <text x={x + w / 2} y={y + 54} textAnchor="middle" fontFamily={MONO} fontSize={10.5} fill="var(--muted-foreground)">
                {n.channelGroups} groups
              </text>
            )}
            {!pt && src && !layout.compact && (
              <text x={x + w / 2} y={y + 54} textAnchor="middle" fontFamily={MONO} fontSize={10.5} fill="var(--muted-foreground)">
                {src}
              </text>
            )}
            {!pt && n.heads && slices > 0 && (
              <text x={x + w / 2} y={y + 54} textAnchor="middle" fontFamily={MONO} fontSize={10.5} fill="var(--muted-foreground)">
                h = {n.heads} heads
              </text>
            )}
            {pt && !layout.compact && !n.channelGroups && (
              <text x={x + w / 2} y={y + 54} textAnchor="middle" fontFamily={MONO} fontSize={10.5} fontWeight={accent ? 700 : undefined} fill={accent ? 'var(--primary)' : 'var(--muted-foreground)'}>
                {pt}
              </text>
            )}
            <SpatialMark node={n} x={x + w / 2} y={y + (pt ? 60 : 46)} />
            {n.kind === 'block' && (
              <text x={x + w - 6} y={y + h - 5} textAnchor="end" fontFamily={HAND} fontSize={11} fill="var(--primary)">
                open ↗
              </text>
            )}
          </g>
        )
      })}
    </svg>
  )
})
