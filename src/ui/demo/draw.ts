/**
 * Draws a demo Visual onto a plain 2-D canvas (used as a texture in the 3D view).
 * DOM only, no React, no Three.js.
 */
import type { Grid, Visual } from '@/presets/examples'

export type CardTheme = 'light' | 'dark'

interface Tokens {
  paper: string
  ink: string
  muted: string
  accent: string
  border: string
  track: string
  tile: string
  accentSoft: string
}

const TOKENS: Record<CardTheme, Tokens> = {
  light: { paper: '#fdfcf8', ink: '#1e1e1e', muted: '#868e96', accent: '#5b5bd6', border: '#ced4da', track: '#e9ecef', tile: '#ffffff', accentSoft: '#b4b4ee' },
  dark: { paper: '#1b1b1f', ink: '#ececec', muted: '#9aa0a6', accent: '#8f8ff0', border: '#495057', track: '#2b2b30', tile: '#26262b', accentSoft: '#52529a' },
}
const FONT = '"Excalifont", "Virgil", cursive'
const MONO = 'ui-monospace, Menlo, monospace'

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

function blit(ctx: CanvasRenderingContext2D, channels: Grid[], x: number, y: number, w: number, h: number, border = '#ced4da') {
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

/** Greedy word wrap to a pixel width (at most 3 lines, the last one ellipsised). */
function wrap(text: string, font: string, width: number): string[] {
  const ctx = document.createElement('canvas').getContext('2d')!
  ctx.font = font
  const lines: string[] = []
  let line = ''
  for (const word of text.split(/\s+/)) {
    const next = line ? `${line} ${word}` : word
    if (ctx.measureText(next).width <= width || !line) line = next
    else {
      lines.push(line)
      line = word
    }
  }
  if (line) lines.push(line)
  if (lines.length > 3) lines.splice(2, lines.length - 2, `${lines[2]}…`)
  return lines
}

const measure = (() => {
  let ctx: CanvasRenderingContext2D | null = null
  return (text: string, font: string): number => {
    ctx ??= document.createElement('canvas').getContext('2d')!
    ctx.font = font
    return ctx.measureText(text).width
  }
})()

/** `text` cut to `max` pixels, with an ellipsis only when it genuinely overflows. */
function fit(text: string, font: string, max: number): string {
  if (measure(text, font) <= max) return text
  let t = text
  while (t.length > 1 && measure(`${t}…`, font) > max) t = t.slice(0, -1)
  return `${t}…`
}

/** A 512-wide card: title, the visual, the caption. Height adapts to the content. */
export function drawVisualCard(visual: Visual | undefined, title: string, theme: CardTheme = 'light'): HTMLCanvasElement {
  const { paper, ink: INK, muted: MUTED, accent: ACCENT, border, track, tile, accentSoft } = TOKENS[theme]
  const W = 512
  const P = 18
  const inner = W - 2 * P
  const ops: ((ctx: CanvasRenderingContext2D, y: number) => void)[] = []
  let H = P + 34

  const add = (h: number, f: (ctx: CanvasRenderingContext2D, y: number) => void) => {
    const y0 = H
    ops.push((ctx) => f(ctx, y0))
    H += h + 8
  }

  if (visual) {
    switch (visual.kind) {
      case 'image': {
        const g = visual.channels[0]
        const s = Math.min(220 / g.h, inner / g.w)
        add(g.h * s, (ctx, y) => blit(ctx, visual.channels, (W - g.w * s) / 2, y, g.w * s, g.h * s, border))
        break
      }
      case 'maps': {
        const n = visual.maps.length
        const cols = Math.min(4, n)
        const rows = Math.ceil(n / cols)
        const cell = Math.floor((inner - (cols - 1) * 8) / cols)
        const ch = Math.round(cell * (visual.maps[0].h / visual.maps[0].w))
        add(rows * (ch + 8) - 8, (ctx, y) =>
          visual.maps.forEach((m, i) => blit(ctx, [m], P + (i % cols) * (cell + 8), y + Math.floor(i / cols) * (ch + 8), cell, ch, border)),
        )
        break
      }
      case 'vector':
        add(44, (ctx, y) => blit(ctx, [{ w: visual.values.length, h: 1, data: visual.values }], P, y, inner, 44, border))
        break
      case 'vectors': {
        const rows = visual.rows.slice(0, 12)
        const rh = Math.max(14, Math.min(26, Math.floor(240 / rows.length)))
        const labelFont = `14px ${MONO}`
        // Label column sized to the longest label, between 64 and 160 px.
        const labelW = Math.round(Math.max(64, Math.min(160, Math.max(...rows.map((r) => measure(r.label, labelFont))))))
        add(rows.length * (rh + 4), (ctx, y) =>
          rows.forEach((r, i) => {
            ctx.fillStyle = INK
            ctx.font = labelFont
            ctx.textAlign = 'right'
            ctx.fillText(fit(r.label, labelFont, labelW), P + labelW, y + i * (rh + 4) + rh * 0.75)
            blit(ctx, [{ w: r.values.length, h: 1, data: r.values }], P + labelW + 8, y + i * (rh + 4), inner - labelW - 8, rh, border)
          }),
        )
        break
      }
      case 'probs': {
        const items = [...visual.items].sort((a, b) => b.p - a.p).slice(0, 5)
        add(items.length * 30, (ctx, y) =>
          items.forEach((it, i) => {
            const yy = y + i * 30
            ctx.font = `${i === 0 ? 'bold ' : ''}17px ${FONT}`
            ctx.fillStyle = i === 0 ? INK : MUTED
            ctx.textAlign = 'right'
            ctx.fillText(fit(it.label, `${i === 0 ? 'bold ' : ''}17px ${FONT}`, 116), P + 120, yy + 18)
            ctx.fillStyle = track
            ctx.fillRect(P + 130, yy + 5, inner - 200, 16)
            ctx.fillStyle = i === 0 ? ACCENT : accentSoft
            ctx.fillRect(P + 130, yy + 5, Math.max(2, (inner - 200) * it.p), 16)
            ctx.textAlign = 'left'
            ctx.font = `14px ${MONO}`
            ctx.fillStyle = MUTED
            ctx.fillText(`${(it.p * 100).toFixed(1)}%`, W - P - 62, yy + 18)
          }),
        )
        break
      }
      case 'tokens': {
        const layout: { t: string; x: number; row: number; w: number; wt?: number }[] = []
        const probe = document.createElement('canvas').getContext('2d')!
        probe.font = `16px ${MONO}`
        let x = P
        let row = 0
        visual.tokens.forEach((t, i) => {
          const w = probe.measureText(t).width + 14
          if (x + w > W - P) {
            x = P
            row++
          }
          layout.push({ t, x, row, w, wt: visual.weights?.[i] })
          x += w + 6
        })
        add((row + 1) * 32, (ctx, y) =>
          layout.forEach((c) => {
            const yy = y + c.row * 32
            ctx.fillStyle = c.wt === undefined ? tile : `rgb(${ramp(c.wt).join(',')})`
            ctx.fillRect(c.x, yy, c.w, 26)
            ctx.strokeStyle = border
            ctx.lineWidth = 1.5
            ctx.strokeRect(c.x, yy, c.w, 26)
            ctx.fillStyle = INK
            ctx.font = `16px ${MONO}`
            ctx.textAlign = 'left'
            ctx.fillText(c.t, c.x + 7, yy + 18)
          }),
        )
        break
      }
      case 'attention': {
        const rowFont = `12px ${MONO}`
        const rowW = Math.round(Math.max(40, Math.min(110, Math.max(...visual.rows.map((r) => measure(r, rowFont)))))) + 6
        const n = Math.max(visual.rows.length, visual.cols.length)
        const cell = Math.max(8, Math.min(26, Math.floor((inner - rowW - 8) / n)))
        const gridW = rowW + 6 + visual.cols.length * cell
        const x0 = Math.round((W - gridW) / 2) // matrix centred in the card
        // Rotated column labels need room above the grid: ~ longest label * sin(45°), capped.
        const colFont = `12px ${MONO}`
        const colRoom = Math.round(Math.min(78, 10 + Math.max(...visual.cols.map((c) => measure(c, colFont))) * 0.72))
        add(colRoom + visual.rows.length * cell + 4, (ctx, y) => {
          const gy = y + colRoom
          ctx.fillStyle = INK
          ctx.font = colFont
          ctx.textAlign = 'left'
          visual.cols.forEach((c, i) => {
            ctx.save()
            ctx.translate(x0 + rowW + 6 + i * cell + cell / 2, gy - 4)
            ctx.rotate(-Math.PI / 4)
            ctx.fillText(fit(c, colFont, 100), 0, 0)
            ctx.restore()
          })
          visual.rows.forEach((r, j) => {
            ctx.fillStyle = INK
            ctx.font = rowFont
            ctx.textAlign = 'right'
            ctx.fillText(fit(r, rowFont, rowW - 6), x0 + rowW, gy + j * cell + cell * 0.7)
            visual.cols.forEach((_, i) => {
              const v = visual.weights.data[j * visual.weights.w + i]
              ctx.fillStyle = `rgb(${ramp(v * 1.6).join(',')})`
              ctx.fillRect(x0 + rowW + 6 + i * cell, gy + j * cell, cell - 1, cell - 1)
            })
          })
        })
        break
      }
    }
    if (visual.caption) {
      const lines = wrap(visual.caption, `17px ${MONO}`, inner)
      add(lines.length * 22, (ctx, y) => {
        ctx.fillStyle = MUTED
        ctx.font = `17px ${MONO}`
        ctx.textAlign = 'center'
        lines.forEach((l, i) => ctx.fillText(l, W / 2, y + 17 + i * 22))
      })
    }
  }
  H += P - 8

  const cv = document.createElement('canvas')
  cv.width = W
  cv.height = H
  const ctx = cv.getContext('2d')!
  ctx.fillStyle = paper
  ctx.fillRect(0, 0, W, H)
  ctx.strokeStyle = ACCENT
  ctx.lineWidth = 4
  ctx.strokeRect(2, 2, W - 4, H - 4)
  ctx.fillStyle = INK
  ctx.font = `24px ${FONT}`
  ctx.textAlign = 'left'
  ctx.fillText(title, P, P + 22)
  for (const op of ops) op(ctx, 0)
  return cv
}
