import type { Grid } from '@/presets/examples'

/** Warm sequential ramp shared with the 2-D panel. */
export function ramp(t: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, t))
  const stops: [number, number, number][] = [[250, 247, 240], [250, 204, 120], [222, 110, 70], [120, 40, 60]]
  const x = u * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  const f = x - i
  return [0, 1, 2].map((c) => Math.round(stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f)) as [number, number, number]
}

export function range(data: Float32Array): [number, number] {
  let lo = Infinity, hi = -Infinity
  for (const v of data) {
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return hi - lo < 1e-9 ? [lo, lo + 1] : [lo, hi]
}

/** Pixels of one grid (heat ramp, sqrt for contrast) or three grids (RGB). */
export function gridImage(channels: Grid[]): ImageData {
  const { w, h } = channels[0]
  const img = new ImageData(w, h)
  const [lo, hi] = channels.length === 3 ? [0, 1] : range(channels[0].data)
  for (let i = 0; i < w * h; i++) {
    const rgb =
      channels.length === 3
        ? [0, 1, 2].map((c) => Math.round(255 * Math.max(0, Math.min(1, channels[c].data[i]))))
        : ramp(Math.sqrt(Math.max(0, (channels[0].data[i] - lo) / (hi - lo))))
    img.data.set([...rgb, 255], i * 4)
  }
  return img
}

export function blit(ctx: CanvasRenderingContext2D, channels: Grid[], x: number, y: number, w: number, h: number, border = '#ced4da') {
  const src = document.createElement('canvas')
  src.width = channels[0].w
  src.height = channels[0].h
  src.getContext('2d')!.putImageData(gridImage(channels), 0, 0)
  ctx.imageSmoothingEnabled = false
  ctx.drawImage(src, x, y, w, h)
  ctx.strokeStyle = border
  ctx.lineWidth = 2
  ctx.strokeRect(x, y, w, h)
}
