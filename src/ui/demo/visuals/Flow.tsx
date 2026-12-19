import type { ReactNode } from 'react'
import type { FlowVisual } from '@/presets/examples'
import { MARKS } from '@/ui/palette'
import { MapPicture } from './Picture'

type Diagram<D extends FlowVisual['diagram']> = Extract<FlowVisual, { diagram: D }>

const HAND = 'font-hand text-[13px] fill-foreground'
const BRANCH_COLORS = [MARKS.blue, MARKS.green, MARKS.orange, MARKS.violet, MARKS.pink]

/** Arrow head at (x, y), pointing along (dx, dy). */
function head(x: number, y: number, dx: number, dy: number): string {
  const s = 5
  return `M${x - s * dx - s * 0.7 * dy} ${y - s * dy - s * 0.7 * dx}L${x} ${y}L${x - s * dx + s * 0.7 * dy} ${y - s * dy + s * 0.7 * dx}`
}

function Stroke({ d, color = 'var(--foreground)', dash }: { d: string; color?: string; dash?: boolean }) {
  return <path d={d} fill="none" stroke={color} strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" strokeDasharray={dash ? '4 3' : undefined} />
}

/** HTML positioned inside the fixed-size canvas of a diagram. */
function At({ x, y, children }: { x: number; y: number; children: ReactNode }) {
  return <div className="absolute" style={{ left: x, top: y }}>{children}</div>
}

function Board({ width, height, label, svg, children }: { width: number; height: number; label: string; svg: ReactNode; children?: ReactNode }) {
  return (
    <div className="relative shrink-0" style={{ width, height }} role="img" aria-label={label}>
      <svg className="absolute inset-0 overflow-visible" width={width} height={height}>{svg}</svg>
      {children}
    </div>
  )
}

function Residual({ v }: { v: Diagram<'residual'> }) {
  const [x, fx, sum] = v.names ?? ['x', 'F(x): correction', 'x + F(x)']
  // x ──▶ [F] ──▶ (+) ──▶ sum, and the shortcut as an arc over F.
  return (
    <Board width={336} height={146} label="Residual block: the input plus a learned correction" svg={
      <>
        <Stroke d={`M80 98H116${head(116, 98, 1, 0)}`} />
        <Stroke d={`M196 98H216${head(216, 98, 1, 0)}`} />
        <Stroke d={`M242 98H258${head(258, 98, 1, 0)}`} />
        <Stroke color={MARKS.orange} d={`M40 58C40 14 229 14 229 84${head(229, 84, 0, 1)}`} />
        <circle cx="229" cy="98" r="12" fill="var(--card)" stroke="var(--foreground)" strokeWidth="1.75" />
        <path d="M223 98h12m-6 -6v12" stroke="var(--foreground)" strokeWidth="1.75" strokeLinecap="round" />
        <text x="134" y="18" textAnchor="middle" className="font-hand text-[13px]" fill="currentColor">{v.shortcut ?? `shortcut: ${x}, unchanged`}</text>
        {([[x, 40], [fx, 157], [sum, 297]] as const).map(([t, cx]) => <text key={cx} x={cx} y="143" textAnchor="middle" className={HAND}>{t}</text>)}
      </>
    }>
      <At x={4} y={60}><MapPicture map={v.x} size={72} /></At>
      <At x={121} y={60}><MapPicture map={v.fx} size={72} /></At>
      <At x={261} y={60}><MapPicture map={v.sum} size={72} /></At>
    </Board>
  )
}

function Branches({ v }: { v: Diagram<'branches'> }) {
  const n = v.branches.length
  const row = Math.max(44, Math.min(60, 200 / n))
  const size = row - 8
  const H = n * row
  const total = v.branches.reduce((s, b) => s + b.channels, 0)
  let cursor = 0
  return (
    <Board width={336} height={H + 18} label="Parallel branches whose channels are concatenated" svg={
      <>
        {v.branches.map((b, i) => {
          const y = i * row + row / 2
          const part = (b.channels / total) * H
          const top = cursor
          cursor += part
          const color = BRANCH_COLORS[i]
          return (
            <g key={b.label}>
              <Stroke color={color} d={`M70 ${H / 2}C100 ${H / 2} 84 ${y} 112 ${y}H196${head(196, y, 1, 0)}`} />
              <rect x="112" y={y - 11} width="64" height="22" rx="5" fill="var(--card)" stroke={color} strokeWidth="1.75" />
              <text x="144" y={y + 4.5} textAnchor="middle" className={HAND}>{b.label}</text>
              <Stroke color={color} d={`M${204 + size} ${y}C272 ${y} 262 ${top + part / 2} 284 ${top + part / 2}`} />
              <rect x="286" y={top + 1} width="16" height={Math.max(2, part - 2)} rx="2" fill={color} />
              <text x="306" y={top + part / 2 + 4} className="fill-foreground font-mono text-[10.5px]">{b.channels}</text>
            </g>
          )
        })}
        <text x="36" y={H / 2 + 48} textAnchor="middle" className={HAND}>same input</text>
        <text x="300" y={H + 15} textAnchor="middle" className={HAND}>= {total} maps</text>
      </>
    }>
      <At x={4} y={H / 2 - 32}><MapPicture map={v.input} size={64} /></At>
      {v.branches.map((b, i) => <At key={b.label} x={200} y={i * row + 4}><MapPicture map={b.map} size={size} /></At>)}
    </Board>
  )
}

function Skips({ v }: { v: Diagram<'skips'> }) {
  const n = v.levels.length
  const row = Math.min(62, 188 / (n + 1))
  const size = row - 12
  const left = (i: number) => 8 + i * 26
  const right = (i: number) => 336 - 8 - size - i * 26
  const mid = 168 - size / 2
  return (
    <Board width={336} height={(n + 1) * row + 8} label="U-Net: the encoder hands its fine maps to the decoder" svg={
      <>
        {v.levels.map((l, i) => {
          const y = i * row + size / 2
          const nextL = i + 1 < n ? left(i + 1) : mid
          const nextR = i + 1 < n ? right(i + 1) : mid
          return (
            <g key={l.label}>
              <Stroke color={MARKS.orange} dash d={`M${left(i) + size + 5} ${y}H${right(i) - 5}${head(right(i) - 5, y, 1, 0)}`} />
              <text x="168" y={y - 5} textAnchor="middle" className={HAND}>{i === 0 ? `copy ${l.label}` : l.label}</text>
              <Stroke d={i + 1 < n ? `M${left(i) + size / 2 + 8} ${y + size / 2 + 2}L${nextL + size / 2} ${y + row - size / 2 - 3}` : `M${left(i) + size / 2} ${y + size / 2 + 2}V${y + row}H${mid - 4}${head(mid - 4, y + row, 1, 0)}`} />
              <Stroke d={i + 1 < n ? `M${nextR + size / 2} ${y + row - size / 2 - 3}L${right(i) + size / 2 - 8} ${y + size / 2 + 2}` : `M${mid + size + 4} ${y + row}H${right(i) + size / 2}V${y + size / 2 + 4}${head(right(i) + size / 2, y + size / 2 + 4, 0, -1)}`} />
            </g>
          )
        })}
        <text x={mid + size + 8} y={n * row + size / 2 + 15} className={HAND}>{v.bottom.label}</text>
      </>
    }>
      {v.levels.map((l, i) => (
        <div key={l.label}>
          <At x={left(i)} y={i * row}><MapPicture map={l.down} size={size} /></At>
          <At x={right(i)} y={i * row}><MapPicture map={l.up} size={size} /></At>
        </div>
      ))}
      <At x={mid} y={n * row}><MapPicture map={v.bottom.map} size={size} /></At>
    </Board>
  )
}

/** Negative = orange, positive = green, undecided = paper. Not by colour alone: the dot also moves up or down. */
const moodColor = (s: number): string => `color-mix(in oklab, ${s < 0 ? MARKS.orange : MARKS.green} ${Math.round(20 + 80 * Math.min(1, Math.abs(s)))}%, var(--card))`

function Bidirectional({ v }: { v: Diagram<'bidirectional'> }) {
  const widths = v.tokens.map((t) => Math.max(24, t.length * 7 + 10))
  const starts = widths.map((_, i) => 18 + widths.slice(0, i).reduce((a, b) => a + b + 4, 0))
  const end = starts[starts.length - 1] + widths[widths.length - 1]
  const W = Math.max(336, end + 22)
  const cx = (i: number) => starts[i] + widths[i] / 2
  const lane = (values: number[], y: number, dir: 1 | -1) => {
    const pts = values.map((s, i) => [cx(i), y - s * 13])
    const from = dir > 0 ? 4 : W - 4
    const to = dir > 0 ? end + 14 : 6
    const order = dir > 0 ? pts : [...pts].reverse()
    const last = order[order.length - 1]
    return (
      <g>
        <path d={`M4 ${y}H${W - 4}`} stroke="var(--border)" strokeDasharray="2 4" />
        <Stroke d={`M${from} ${y}${order.map(([x, py]) => `L${x} ${py}`).join('')}L${to} ${last[1]}${head(to, last[1], dir, 0)}`} />
        {pts.map(([x, py], i) => <circle key={i} cx={x} cy={py} r="5.5" fill={moodColor(values[i])} stroke="var(--foreground)" strokeWidth="1.5" />)}
      </g>
    )
  }
  return (
    <Board width={W} height={v.verdict ? 196 : 172} label="The sentence read in both directions" svg={
      <>
        <text x="4" y="12" className={HAND}>reads → (up = positive, down = negative)</text>
        {lane(v.forward, 40, 1)}
        {v.tokens.map((t, i) => {
          const linked = v.link && (i === v.link.from || i === v.link.to)
          return (
            <g key={i}>
              <rect x={starts[i]} y="74" width={widths[i]} height="22" rx="5" fill="var(--card)" stroke={linked ? MARKS.violet : 'var(--border)'} strokeWidth="1.75" />
              <text x={cx(i)} y="89" textAnchor="middle" className="fill-foreground font-mono text-[11px]">{t}</text>
            </g>
          )
        })}
        {v.link && (
          <>
            <Stroke color={MARKS.violet} d={`M${cx(v.link.from)} 98Q${(cx(v.link.from) + cx(v.link.to)) / 2} 112 ${cx(v.link.to)} 100${head(cx(v.link.to), 100, Math.sign(cx(v.link.to) - cx(v.link.from)) * 0.7, -0.7)}`} />
            <text x={Math.min(W - 60, Math.max(60, (cx(v.link.from) + cx(v.link.to)) / 2))} y="119" textAnchor="middle" className={HAND}>{v.link.label}</text>
          </>
        )}
        {lane(v.backward, 144, -1)}
        <text x={W - 4} y="170" textAnchor="end" className={HAND}>← reads</text>
        {v.verdict && <text x={W / 2} y="192" textAnchor="middle" className="fill-foreground font-hand text-[15px]">both ends → {v.verdict.label} {Math.round(v.verdict.p * 100)}%</text>}
      </>
    } />
  )
}

function Chips({ tokens, current, until }: { tokens: string[]; current?: number; until?: number }) {
  return tokens.map((t, i) => (
    <span key={i} className={`rounded-[4px_6px_5px_7px] border-[1.5px] px-1 py-0.5 text-center font-mono text-[11px] ${i === current ? 'border-primary bg-accent font-semibold' : 'border-border'} ${until !== undefined && i > until ? 'border-dashed opacity-40' : ''}`}>{t}</span>
  ))
}

function Generation({ v }: { v: Diagram<'generation'> }) {
  const now = v.current
  const cols = { gridTemplateColumns: `repeat(${v.shifted.length}, minmax(2.6rem, auto))` }
  return (
    <div className="flex flex-col items-center gap-1" role="img" aria-label="The decoder reads the source and the words already written, and predicts the next one">
      <p className="font-hand text-[13px]">Source, read all at once</p>
      <div className="flex flex-wrap justify-center gap-1"><Chips tokens={v.source} /></div>
      <p className="font-hand text-[13px] leading-none" style={{ color: MARKS.orange }}>↓ cross-attention</p>
      <p className="font-hand text-[13px]">Target so far{now === undefined ? ', shifted right' : ' (faded: hidden future)'}</p>
      <div className="grid gap-x-1 gap-y-0.5" style={cols}>
        <Chips tokens={v.shifted} current={now} until={now} />
        {v.predicted.map((_, i) => <span key={i} className={`text-center text-[13px] leading-none ${now !== undefined && i > now ? 'opacity-30' : ''}`}>↓</span>)}
        {v.predicted.map((q, i) => (
          <span key={`p${i}`} className={`rounded-[4px_6px_5px_7px] border-[1.5px] px-1 py-0.5 text-center font-mono text-[11px] ${now !== undefined && i > now ? 'opacity-40' : ''} ${i === now ? 'font-semibold' : ''}`} style={{ borderColor: i === now ? MARKS.green : undefined, background: `color-mix(in oklab, ${MARKS.green} ${Math.round(40 * q.p)}%, var(--card))` }}>
            {q.token}
            <span className="block text-[9.5px] font-normal text-muted-foreground">{Math.round(q.p * 100)}%</span>
          </span>
        ))}
      </div>
      <p className="font-hand text-[13px]">Predicted next word</p>
    </div>
  )
}

export function Flow({ visual }: { visual: FlowVisual }) {
  switch (visual.diagram) {
    case 'residual': return <Residual v={visual} />
    case 'branches': return <Branches v={visual} />
    case 'skips': return <Skips v={visual} />
    case 'bidirectional': return <Bidirectional v={visual} />
    case 'generation': return <Generation v={visual} />
  }
}
