import { useMemo } from 'react'
import type { Grid, Visual } from '@/presets/examples'
import { Latent } from './Latent'
import { Overlay } from './Overlay'
import { MapPicture, Picture, VectorStrip } from './Picture'

/** Rows of numbers as one picture: labels are unreadable this small. */
function Matrix({ rows, size }: { rows: Float32Array[]; size: number }) {
  const g = useMemo<Grid>(() => {
    const w = Math.min(48, ...rows.map((r) => r.length))
    const h = 28 // a few thick bands, whatever the number of rows
    const data = new Float32Array(w * h)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const row = rows[Math.floor((y * rows.length) / h)]
      data[y * w + x] = row[Math.floor((x * row.length) / w)]
    }
    return { w, h, data }
  }, [rows])
  return <MapPicture map={g} size={size * 1.4} scale="linear" />
}

const chip = 'rounded-[4px_6px_5px_7px] border-[1.5px] border-border px-1 font-mono text-[10.5px] leading-4'

/** A visual at a glance, about `size` px high: what the previous stop left behind. */
export function Thumb({ visual, size }: { visual: Visual; size: number }) {
  const rows = useMemo(() => (visual.kind === 'vectors' ? visual.rows.map((r) => r.values) : []), [visual])
  switch (visual.kind) {
    case 'image': return <Picture channels={visual.channels} size={size} scale={visual.scale ?? 'gray'} />
    case 'overlay': return <Overlay visual={visual} size={size} bare />
    case 'maps':
      // A little stack: several channels, not one picture.
      return (
        <div className="relative" style={{ width: size + 8, height: size + 6 }}>
          {visual.maps.slice(0, 3).map((m, i) => ({ m, i })).reverse().map(({ m, i }) => (
            <div key={i} className="absolute" style={{ left: i * 4, bottom: i * 3 }}><MapPicture map={m} size={size} /></div>
          ))}
        </div>
      )
    case 'vector': return <div style={{ width: size * 1.6 }}><VectorStrip values={visual.values} height={14} /></div>
    case 'vectors': return <Matrix rows={rows} size={size} />
    case 'attention': return <MapPicture map={visual.weights} size={size} />
    case 'probs': {
      const best = visual.items.reduce((a, b) => (b.p > a.p ? b : a))
      return <span className={chip}>{best.label} {Math.round(best.p * 100)}%</span>
    }
    case 'tokens':
      return (
        <div className="flex max-w-28 flex-wrap gap-0.5">
          {visual.tokens.slice(0, 4).map((t, i) => <span key={i} className={chip}>{t}</span>)}
          {visual.tokens.length > 4 && <span className="text-[11px] leading-4">…</span>}
        </div>
      )
    case 'latent': return <Latent visual={visual} width={size * 1.5} height={size} bare />
    case 'compare':
      if (visual.relation !== 'versus') return <Thumb visual={visual.right.visual} size={size} />
      return <div className="flex items-start gap-1">{[visual.left, visual.right].map(({ label, visual }) => (
        <div key={label} className="min-w-0">
          <Thumb visual={visual} size={size * 0.65} />
          <span className="block max-w-16 text-[10px] leading-tight">{label}</span>
        </div>
      ))}</div>
    case 'strip': {
      const current = visual.frames[visual.frames.length - 1]
      return <div>
        <Thumb visual={current.visual} size={size} />
        <span className="block max-w-24 text-[10px] leading-tight">{current.label}</span>
      </div>
    }
    case 'flow':
      switch (visual.diagram) {
        case 'residual': return <MapPicture map={visual.sum} size={size} />
        case 'branches': return <Thumb visual={{ kind: 'maps', maps: visual.branches.map((b) => b.map), total: visual.branches.length }} size={size} />
        case 'skips': return <MapPicture map={visual.levels[0].up} size={size} />
        case 'bidirectional': return <span className={chip}>{visual.verdict ? visual.verdict.label : `→ ← ${visual.tokens.length} tokens`}</span>
        case 'generation': return <span className={chip}>→ {visual.predicted[visual.current ?? visual.predicted.length - 1].token}</span>
      }
  }
}
