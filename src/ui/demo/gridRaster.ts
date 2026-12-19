/** Grid → pixels. DOM only (ImageData), no React. */
import type { Grid } from '@/presets/examples'
import type { Theme } from '@/ui/theme'

type RGB = [number, number, number]

/** Zero melts into the card and the strongest value stands out, whatever the theme. */
const STOPS: Record<Theme, RGB[]> = {
  light: [[250, 247, 240], [250, 204, 120], [222, 110, 70], [120, 40, 60]],
  dark: [[36, 35, 41], [122, 48, 74], [226, 112, 72], [255, 226, 150]],
}

/** Warm sequential ramp. */
export function ramp(t: number, theme: Theme): RGB {
  const stops = STOPS[theme]
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  const f = x - i
  return [0, 1, 2].map((c) => Math.round(stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f)) as RGB
}

export const rampCss = (t: number, theme: Theme): string => `rgb(${ramp(t, theme).join(',')})`

/** Ink readable on `rampCss(t, theme)`. */
export function inkOn(t: number, theme: Theme): string {
  const [r, g, b] = ramp(t, theme)
  return 0.299 * r + 0.587 * g + 0.114 * b > 135 ? '#1e1e1e' : '#f4f2ec'
}

export function range(data: Float32Array): [number, number] {
  let lo = Infinity, hi = -Infinity
  for (const v of data) {
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return hi - lo < 1e-9 ? [lo, lo + 1] : [lo, hi]
}

export type Scale = 'gray' | 'heat' | 'linear'

/** Three grids: RGB. One grid: greys, or the heat ramp (`heat` lifts the small values, `linear` does not). */
export function gridImage(channels: Grid[], scale: Scale, theme: Theme): ImageData {
  const { w, h } = channels[0]
  const img = new ImageData(w, h)
  const rgb = channels.length === 3
  const [lo, hi] = rgb ? [0, 1] : range(channels[0].data)
  for (let i = 0; i < w * h; i++) {
    let px: RGB
    if (rgb) px = channels.map((c) => Math.round(255 * Math.max(0, Math.min(1, c.data[i])))) as RGB
    else {
      const t = (channels[0].data[i] - lo) / (hi - lo)
      if (scale === 'gray') px = [0, 0, 0].map(() => Math.round(18 + 230 * t)) as RGB
      else px = ramp(scale === 'heat' ? Math.sqrt(t) : t, theme)
    }
    img.data.set([...px, 255], i * 4)
  }
  return img
}

/** A mask as one colour. `ink`: the value is the opacity; else a flat veil where it is above 0.5. */
export function maskImage(mask: Grid, color: string, ink: boolean): ImageData {
  const img = new ImageData(mask.w, mask.h)
  const n = parseInt(color.slice(1), 16)
  const rgb: RGB = [n >> 16, (n >> 8) & 255, n & 255]
  mask.data.forEach((v, i) => img.data.set([...rgb, ink ? Math.round(255 * Math.max(0, Math.min(1, v))) : v > 0.5 ? 120 : 0], i * 4))
  return img
}

/** Outline of the pixels above 0.5, as an SVG path in pixel units of the mask. */
export function maskOutline({ w, h, data }: Grid): string {
  const on = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && data[y * w + x] > 0.5
  let d = ''
  for (let y = 0; y <= h; y++) {
    for (let x = 0; x <= w; x++) {
      if (on(x, y) !== on(x - 1, y)) d += `M${x} ${y}v1`
      if (on(x, y) !== on(x, y - 1)) d += `M${x} ${y}h1`
    }
  }
  return d
}
