import type { BasicVisual, Visual } from '@/presets/examples'
import { MARKS } from '@/ui/palette'
import { inkOn, rampCss } from './gridRaster'
import { useDemoTheme } from './themeContext'
import { Flow } from './visuals/Flow'
import { Latent } from './visuals/Latent'
import { Overlay, RegionKey } from './visuals/Overlay'
import { MapPicture, Picture, VectorStrip } from './visuals/Picture'

type Of<K extends BasicVisual['kind']> = Extract<BasicVisual, { kind: K }>

const MONO_NOTE = 'font-mono text-[11px] text-muted-foreground'

function Maps({ v, size }: { v: Of<'maps'>; size: number }) {
  const n = v.maps.length
  // More than 4 maps: a 4-column grid (8 maps = 4 x 2, never 7 + 1).
  const cols = Math.min(4, n)
  const cell = Math.min(n > 4 ? 78 : 112, Math.floor((size - (cols - 1) * 6) / cols))
  const more = v.total - n
  return (
    <div>
      <div className="mx-auto grid w-fit items-end justify-items-center gap-1.5" style={{ gridTemplateColumns: `repeat(${cols}, auto)` }}>
        {v.maps.map((m, i) => <MapPicture key={i} map={m} size={cell} />)}
      </div>
      {more > 0 && !/ of /.test(v.caption ?? '') && <p className={`mt-1 text-center ${MONO_NOTE}`}>+{more.toLocaleString('en-US')} more maps</p>}
    </div>
  )
}

function Probs({ v, dense }: { v: Of<'probs'>; dense: boolean }) {
  const ranked = [...v.items].sort((a, b) => b.p - a.p)
  const items = ranked.slice(0, dense ? 4 : 6)
  const target = ranked.find((i) => i.label === v.target)
  if (target && !items.includes(target)) items[items.length - 1] = target // the right answer always shows
  return (
    <div className={`grid w-full items-center gap-x-2 gap-y-1 text-[12px] ${dense ? 'grid-cols-[auto_minmax(2.5rem,1fr)_auto]' : 'grid-cols-[auto_minmax(6rem,1fr)_auto]'}`}>
      {items.map((it, i) => (
        <div key={it.label} className="contents">
          <span className={`max-w-32 truncate text-right ${i === 0 ? 'font-semibold' : 'text-muted-foreground'}`} title={it.label}>
            {it.label === v.target && <span className="mr-1" style={{ color: MARKS.pink }} aria-label="target">◎</span>}
            {it.label}
          </span>
          <div className="h-3.5 rounded-[2px_4px_3px_2px] bg-muted">
            <div className={`h-full rounded-[2px_4px_3px_2px] ${i === 0 ? 'bg-primary' : 'bg-primary/45'}`} style={{ width: `${Math.max(1, it.p * 100)}%` }} />
          </div>
          <span className="text-right font-mono tabular-nums">{(it.p * 100).toFixed(it.p < 0.0995 ? 1 : 0)}%</span>
        </div>
      ))}
      {target && <p className="col-span-3 text-center font-hand text-[13px]"><span style={{ color: MARKS.pink }}>◎</span> the right answer</p>}
    </div>
  )
}

function Tokens({ v }: { v: Of<'tokens'> }) {
  const theme = useDemoTheme()
  return (
    <div className="flex flex-wrap justify-center gap-1">
      {v.tokens.map((t, i) => {
        const w = v.weights?.[i]
        return (
          <span key={i} className="rounded-[5px_7px_6px_8px] border-[1.5px] border-border px-1.5 py-0.5 font-mono text-[12px]" style={w === undefined ? undefined : { background: rampCss(w, theme), color: inkOn(w, theme) }}>
            {t}
          </span>
        )
      })}
    </div>
  )
}

function Attention({ v, size }: { v: Of<'attention'>; size: number }) {
  const theme = useDemoTheme()
  const cell = Math.max(13, Math.min(34, Math.floor((size - 70) / Math.max(v.rows.length, v.cols.length))))
  const longest = Math.max(...v.cols.map((c) => c.length))
  const peak = Math.max(...v.weights.data, 1e-6)
  return (
    <div className="grid w-fit gap-px overflow-visible" style={{ gridTemplateColumns: `auto repeat(${v.cols.length}, ${cell}px)`, paddingRight: Math.max(0, longest * 4.6 - cell / 2) }}>
      <span />
      {v.cols.map((c, i) => (
        <span key={i} className="relative" style={{ height: Math.min(64, 12 + longest * 4.8) }}>
          <span className="absolute bottom-0.5 left-1/2 origin-bottom-left -rotate-45 whitespace-nowrap font-mono text-[11px] leading-none">{c}</span>
        </span>
      ))}
      {v.rows.map((r, y) => [
        <span key={`r${y}`} className="pr-1.5 text-right font-mono text-[11px]" style={{ lineHeight: `${cell}px` }}>{r}</span>,
        ...v.cols.map((_, x) => {
          const w = v.weights.data[y * v.weights.w + x]
          const t = w / peak
          return (
            <span key={`${y}-${x}`} title={`${r} → ${v.cols[x]}: ${w.toFixed(2)}`} className="text-center font-mono text-[9.5px] tabular-nums" style={{ width: cell, height: cell, lineHeight: `${cell}px`, background: rampCss(t, theme), color: inkOn(t, theme) }}>
              {cell >= 26 && t > 0.35 ? w.toFixed(1).replace(/^0/, '') : ''}
            </span>
          )
        }),
      ])}
    </div>
  )
}

/** `size`: room on the longest side, in px. Captions are left to the caller. */
function Basic({ v, size }: { v: BasicVisual; size: number }) {
  switch (v.kind) {
    case 'image': return <Picture channels={v.channels} size={Math.min(size, 176)} scale={v.scale ?? 'gray'} />
    case 'overlay':
      return (
        <div className="flex flex-col items-center gap-1">
          <Overlay visual={v} size={Math.min(size, 188)} />
          <RegionKey regions={v.regions} />
        </div>
      )
    case 'maps': return <Maps v={v} size={size} />
    case 'vector': return <div className="w-full"><VectorStrip values={v.values} height={30} /></div>
    case 'vectors': {
      const tall = v.rows.length <= 5
      return (
        <div className="grid w-full grid-cols-[auto_minmax(0,1fr)] items-center gap-x-2" style={{ rowGap: tall ? 6 : 3 }}>
          {v.rows.map((r, i) => (
            <div key={i} className="contents">
              <span className="max-w-36 truncate text-right font-mono text-[11px] leading-none" title={r.label}>{r.label}</span>
              <VectorStrip values={r.values} height={tall ? 20 : 11} />
            </div>
          ))}
        </div>
      )
    }
    case 'probs': return <Probs v={v} dense={size < 220} />
    case 'tokens': return <Tokens v={v} />
    case 'attention': return <Attention v={v} size={size} />
    case 'latent': return <Latent visual={v} width={size} height={Math.min(190, Math.round(size * 0.72))} />
  }
}

const Caption = ({ children }: { children?: string }) => children ? <p className={`mt-1.5 max-w-[336px] text-center leading-snug ${MONO_NOTE}`}>{children}</p> : null

function Body({ visual, width }: { visual: Visual; width: number }) {
  switch (visual.kind) {
    case 'compare': {
      const { left, right, relation = 'becomes', op } = visual
      const versus = relation === 'versus'
      const side = Math.floor((width - 60) / 2)
      return (
        <div className="flex w-full items-center justify-center gap-2">
          {[left, right].map((p, i) => [
            i === 1 && (
              <div key="op" className="flex shrink-0 flex-col items-center font-hand text-[13px] leading-tight" style={{ width: 44 }}>
                {op && <span className="text-center">{op}</span>}
                <span className="text-[17px] leading-none" style={versus ? { color: MARKS.pink } : undefined}>{versus ? (op ? '↔' : 'vs') : '→'}</span>
              </div>
            ),
            <figure key={i} className="flex min-w-0 flex-col items-center gap-1" style={{ width: side }}>
              <figcaption className="text-center font-hand text-[13px] leading-tight">{p.label}</figcaption>
              <Basic v={p.visual} size={side} />
              <Caption>{p.visual.caption}</Caption>
            </figure>,
          ])}
        </div>
      )
    }
    case 'strip': {
      const n = visual.frames.length
      const side = Math.min(150, Math.floor((width - (n - 1) * 16) / n))
      return (
        <div className="flex w-full items-start justify-center">
          {visual.frames.map((f, i) => [
            i > 0 && <span key={`a${i}`} className="w-4 shrink-0 text-center text-[13px] text-muted-foreground" style={{ lineHeight: `${side}px` }}>→</span>,
            <figure key={i} className="flex flex-col items-center gap-1" style={{ width: side }}>
              <div className="flex w-full items-center justify-center" style={{ minHeight: side }}><Basic v={f.visual} size={side} /></div>
              <figcaption className="text-center font-hand text-[12.5px] leading-tight">{f.label}</figcaption>
            </figure>,
          ])}
        </div>
      )
    }
    case 'flow': return <Flow visual={visual} />
    default: return <Basic v={visual} size={width} />
  }
}

/** A demo visual with its caption, at most `width` px wide. */
export function VisualView({ visual, width = 336 }: { visual: Visual; width?: number }) {
  return (
    <div className="flex w-full flex-col items-center" style={{ maxWidth: visual.kind === 'flow' ? undefined : width }}>
      <Body visual={visual} width={width} />
      <Caption>{visual.caption}</Caption>
    </div>
  )
}
