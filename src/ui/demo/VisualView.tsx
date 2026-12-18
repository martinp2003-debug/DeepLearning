import { useEffect, useRef } from 'react'
import type { Grid, Visual } from '@/presets/examples'

/** Warm sequential ramp (paper → amber → ink-red), readable in light and dark. */
function ramp(t: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, t))
  const stops: [number, number, number][] = [[250, 247, 240], [250, 204, 120], [222, 110, 70], [120, 40, 60]]
  const x = u * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  const f = x - i
  return [0, 1, 2].map((c) => Math.round(stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f)) as [number, number, number]
}

function range(data: Float32Array): [number, number] {
  let lo = Infinity, hi = -Infinity
  for (const v of data) {
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return hi - lo < 1e-9 ? [lo, lo + 1] : [lo, hi]
}

/** Draws one grid (heat ramp) or three grids (RGB) into a canvas at native resolution; CSS scales it, pixelated. */
function GridCanvas({ channels, size, label }: { channels: Grid[]; size: number; label?: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const cv = ref.current
    if (!cv) return
    const { w, h } = channels[0]
    cv.width = w
    cv.height = h
    const ctx = cv.getContext('2d')
    if (!ctx) return
    const img = ctx.createImageData(w, h)
    const ranges = channels.map((g) => (channels.length === 3 ? ([0, 1] as [number, number]) : range(g.data)))
    for (let i = 0; i < w * h; i++) {
      let rgb: [number, number, number]
      if (channels.length === 3) rgb = [0, 1, 2].map((c) => Math.round(255 * Math.max(0, Math.min(1, channels[c].data[i])))) as [number, number, number]
      else {
        const [lo, hi] = ranges[0]
        rgb = ramp(Math.sqrt(Math.max(0, (channels[0].data[i] - lo) / (hi - lo))))
      }
      img.data.set([...rgb, 255], i * 4)
    }
    ctx.putImageData(img, 0, 0)
  }, [channels])
  const aspect = channels[0].w / channels[0].h
  return (
    <figure className="flex flex-col items-center gap-0.5">
      <canvas ref={ref} style={{ width: size * Math.min(1, aspect), height: size / Math.max(1, aspect), imageRendering: 'pixelated' }} className="rounded-[3px] border border-border" />
      {label && <figcaption className="font-mono text-[10px] text-muted-foreground">{label}</figcaption>}
    </figure>
  )
}

function Strip({ values, height = 18 }: { values: Float32Array; height?: number }) {
  const g: Grid = { w: values.length, h: 1, data: values }
  return (
    <div className="w-full" style={{ height }}>
      <GridCanvasStretch grid={g} />
    </div>
  )
}

function GridCanvasStretch({ grid }: { grid: Grid }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const cv = ref.current
    const ctx = cv?.getContext('2d')
    if (!cv || !ctx) return
    cv.width = grid.w
    cv.height = grid.h
    const img = ctx.createImageData(grid.w, grid.h)
    const [lo, hi] = range(grid.data)
    grid.data.forEach((v, i) => img.data.set([...ramp((v - lo) / (hi - lo)), 255], i * 4))
    ctx.putImageData(img, 0, 0)
  }, [grid])
  return <canvas ref={ref} className="size-full rounded-[3px] border border-border" style={{ imageRendering: 'pixelated' }} />
}

export function VisualView({ visual }: { visual: Visual }) {
  const caption = visual.caption && <p className="mt-1 text-center font-mono text-[11px] text-muted-foreground">{visual.caption}</p>
  switch (visual.kind) {
    case 'image':
      return (
        <div className="flex flex-col items-center">
          <GridCanvas channels={visual.channels} size={150} />
          {caption}
        </div>
      )
    case 'maps':
      return (
        <div>
          {/* More than 4 maps: a 4-column grid (8 maps = 4 x 2, never 7 + 1). */}
          <div className={visual.maps.length > 4 ? 'mx-auto grid w-fit grid-cols-4 items-end justify-items-center gap-1.5' : 'flex flex-wrap items-end justify-center gap-1.5'}>
            {visual.maps.map((m, i) => (
              <GridCanvas key={i} channels={[m]} size={visual.maps.length > 4 ? 68 : 96} />
            ))}
            {visual.maps.length <= 4 && visual.total > visual.maps.length && <span className="self-center font-mono text-[11px] text-muted-foreground">+{visual.total - visual.maps.length}</span>}
          </div>
          {visual.maps.length > 4 && visual.total > visual.maps.length && (
            <p className="mt-1 text-center font-mono text-[11px] text-muted-foreground">+{visual.total - visual.maps.length} more maps</p>
          )}
          {caption}
        </div>
      )
    case 'vector':
      return (
        <div className="w-full">
          <Strip values={visual.values} height={26} />
          {caption}
        </div>
      )
    case 'vectors':
      return (
        <div className="flex w-full flex-col gap-1">
          {visual.rows.map((r, i) => (
            <div key={i} className="grid grid-cols-[minmax(3rem,auto)_1fr] items-center gap-2">
              <span className="truncate text-right font-mono text-[11px]">{r.label}</span>
              <Strip values={r.values} height={12} />
            </div>
          ))}
          {caption}
        </div>
      )
    case 'probs': {
      const items = [...visual.items].sort((a, b) => b.p - a.p).slice(0, 6)
      return (
        <div className="flex w-full flex-col gap-1">
          {items.map((it, i) => (
            <div key={it.label} className="grid grid-cols-[5rem_1fr_3rem] items-center gap-2 text-[12px]">
              <span className={`truncate text-right ${i === 0 ? 'font-medium' : 'text-muted-foreground'}`}>{it.label}</span>
              <div className="h-3 rounded-[2px] bg-muted">
                <div className={`h-full rounded-[2px] transition-[width] duration-700 ${i === 0 ? 'bg-primary' : 'bg-primary/35'}`} style={{ width: `${Math.max(1, it.p * 100)}%` }} />
              </div>
              <span className="font-mono tabular-nums text-muted-foreground">{(it.p * 100).toFixed(1)}%</span>
            </div>
          ))}
          {caption}
        </div>
      )
    }
    case 'tokens':
      return (
        <div>
          <div className="flex flex-wrap justify-center gap-1">
            {visual.tokens.map((t, i) => {
              const w = visual.weights?.[i]
              return (
                <span key={i} className="rounded-[5px_7px_6px_8px] border-[1.5px] border-border px-1.5 py-0.5 font-mono text-[12px]" style={w === undefined ? undefined : { background: `rgba(${ramp(w).join(',')}, 0.9)` }}>
                  {t}
                </span>
              )
            })}
          </div>
          {caption}
        </div>
      )
    case 'attention': {
      const cell = Math.max(12, Math.min(26, Math.floor(220 / Math.max(visual.rows.length, visual.cols.length))))
      return (
        <div className="flex flex-col items-center overflow-visible pt-8">
          <div className="grid gap-px overflow-visible" style={{ gridTemplateColumns: `auto repeat(${visual.cols.length}, ${cell}px)` }}>
            <span />
            {visual.cols.map((c, i) => (
              <span key={i} className="h-12 origin-bottom-left translate-x-1/2 -rotate-45 self-end overflow-visible whitespace-nowrap font-mono text-[10px]">{c}</span>
            ))}
            {visual.rows.map((r, y) => [
              <span key={`r${y}`} className="pr-1 text-right font-mono text-[10px] leading-none" style={{ lineHeight: `${cell}px` }}>{r}</span>,
              ...visual.cols.map((_, x) => {
                const v = visual.weights.data[y * visual.weights.w + x]
                return <span key={`${y}-${x}`} title={v.toFixed(2)} style={{ width: cell, height: cell, background: `rgb(${ramp(v * 1.6).join(',')})` }} />
              }),
            ])}
          </div>
          {caption}
        </div>
      )
    }
  }
}
