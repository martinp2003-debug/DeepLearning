import type { Grid, Visual } from './types'
import { at, conv, gauss, grid, kernels, luminance, maxPool, mix, relu, resize, rng } from './synth'

type Color = [number, number, number]
type Point = [number, number]
type Bounds = [left: number, top: number, right: number, bottom: number]
type Figure = { box: Bounds; color: Color }

function ellipse(x: number, y: number, cx: number, cy: number, rx: number, ry: number) {
  return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
}

function rgb(size: number, pixel: (x: number, y: number) => Color): Grid[] {
  const channels = [grid(size, size), grid(size, size), grid(size, size)]
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const color = pixel((x + 0.5) / size, (y + 0.5) / size)
      channels.forEach((g, c) => { g.data[y * size + x] = color[c] })
    }
  }
  return channels
}

export function dogImage(): Grid[] {
  const random = rng(731)
  return rgb(144, (x, y) => {
    const d = (cx: number, cy: number, rx: number, ry: number) => ellipse(x, y, cx, cy, rx, ry)
    const texture = 0.018 * gauss(random) + 0.028 * Math.cos(125 * x + 17 * Math.cos(17 * y))
    const cheek = Math.min(d(0.39, 0.58, 0.16, 0.19), d(0.61, 0.58, 0.16, 0.19))
    const ear = Math.min(d(0.28 + 0.19 * (y - 0.32), 0.46, 0.10, 0.23), d(0.72 - 0.19 * (y - 0.32), 0.46, 0.10, 0.23))
    const eyes = Math.min(d(0.405, 0.445, 0.033, 0.036), d(0.595, 0.445, 0.033, 0.036))
    const head = d(0.5, 0.48, 0.239, 0.248)
    let color: Color = [0.42 - 0.1 * y, 0.59 - 0.15 * y, 0.53 - 0.15 * y]
    if (d(0.5, 0.86, 0.32, 0.26) < 1) color = [0.74, 0.52, 0.28]
    if (ear < 1) color = [0.51, 0.29, 0.13]
    if (head < 1) color = [0.84 - 0.09 * head, 0.64 - 0.12 * head, 0.39 - 0.1 * head]
    if (cheek < 1 && y > 0.49 && x > 0.32 && x < 0.68) color = [0.87, 0.71, 0.49]
    if (d(0.5, 0.7, 0.084, 0.053) < 1) color = [0.21, 0.1, 0.10]
    if (d(0.5, 0.717, 0.04, 0.029) < 1) color = [0.85, 0.45, 0.47]
    if (d(0.5, 0.58, 0.088, 0.065) < 1) color = [0.17, 0.115, 0.095]
    if (eyes < 1) color = [0.18, 0.11, 0.07]
    if (Math.min(d(0.397, 0.432, 0.009, 0.010), d(0.588, 0.432, 0.009, 0.010)) < 1) color = [0.93, 0.86, 0.74]
    return [color[0] + texture, color[1] + texture, color[2] + texture]
  })
}

const car: Figure = { box: [0.12, 0.49, 0.58, 0.80], color: [0.98, 0.79, 0.25] }
const person: Figure = { box: [0.70, 0.28, 0.87, 0.76], color: [0.36, 0.94, 0.73] }
const figures = [car, person]

function inside(x: number, y: number, [left, top, right, bottom]: Bounds) {
  return x >= left && x <= right && y >= top && y <= bottom
}

function local(x: number, y: number, [left, top, right, bottom]: Bounds): Point {
  return [(x - left) / (right - left), (y - top) / (bottom - top)]
}

function carPixel(x: number, y: number): Color | undefined {
  const [u, v] = local(x, y, car.box)
  if (Math.min(ellipse(u, v, 0.2, 0.79, 0.092, 0.21), ellipse(u, v, 0.8, 0.79, 0.092, 0.21)) < 1) return [0.11, 0.13, 0.18]
  if (v >= 0.42 && v <= 0.72 && u >= 0.025 && u <= 0.975) {
    return u > 0.86 ? [0.93, 0.83, 0.49] : [0.72, 0.22, 0.20]
  }
  if (v <= 0.45 && v >= 0.04 && Math.abs(u - 0.51) < 0.24 + 0.31 * v) {
    return v > 0.12 && v < 0.34 && Math.abs(u - 0.51) > 0.03 ? [0.54, 0.73, 0.77] : [0.62, 0.21, 0.19]
  }
}

function personPixel(u: number, v: number): Color | undefined {
  if (ellipse(u, v, 0.5, 0.13, 0.28, 0.125) < 1) return [0.69, 0.46, 0.31]
  if (ellipse(u, v, 0.5, 0.43, 0.46, 0.205) < 1) return [0.12, 0.45, 0.43]
  const foot = 0.18 + (v - 0.5) * 0.31
  if (v > 0.56 && v < 0.98 && Math.abs(Math.abs(u - 0.5) - foot) < 0.125) return [0.21, 0.24, 0.34]
}

let scene: Grid[] | undefined

export function streetImage() {
  return scene ??= rgb(144, (x, y) => {
    if (inside(x, y, person.box)) {
      const color = personPixel(...local(x, y, person.box))
      if (color) return color
    }
    if (inside(x, y, car.box)) {
      const color = carPixel(x, y)
      if (color) return color
    }
    const building = Math.floor(x * 7)
    const roof = [0.21, 0.09, 0.17, 0.25, 0.12, 0.19, 0.07][building]
    if (y < roof) return [0.58 + 0.3 * y, 0.74 + 0.2 * y, 0.82 + 0.1 * y]
    if (y < 0.57) {
      const window = (x * 19) % 1 < 0.53 && (y * 14) % 1 < 0.55
      return window ? [0.36, 0.44, 0.44] : [0.54 + 0.038 * building, 0.52 + 0.02 * building, 0.50 + 0.012 * building]
    }
    if (y < 0.69) return [0.72, 0.70, 0.65]
    if (y > 0.90 && y < 0.915 && (x * 7) % 1 < 0.60) return [0.91, 0.87, 0.64]
    return [0.25 + 0.13 * y, 0.28 + 0.11 * y, 0.33 + 0.07 * y]
  })
}

function sceneOutline(figures: Figure[], caption: string): Visual {
  const source = streetImage()
  const channels = source.map((channel, c) => grid(channel.w, channel.h, (i, j) => {
    const x = i / channel.w
    const y = j / channel.h
    const t = 0.014
    const match = figures.find(({ box: [a, b, d, e] }) =>
      inside(x, y, [a - t, b - t, d + t, e + t]) && !inside(x, y, [a + t, b + t, d - t, e - t]))
    return match?.color[c] ?? channel.data[j * channel.w + i]
  }))
  return { kind: 'image', channels, caption }
}

export function detections(): Visual {
  return sceneOutline(figures, 'Two retained boxes · car and person')
}

export function proposals(): Visual {
  const candidates = [
    { box: [0.09, 0.47, 0.62, 0.83], color: [0.97, 0.82, 0.32] },
    { box: [0.14, 0.51, 0.62, 0.79], color: [0.86, 0.63, 0.30] },
    { box: [0.68, 0.24, 0.88, 0.78], color: [0.38, 0.92, 0.73] },
    { box: [0.73, 0.31, 0.91, 0.80], color: [0.40, 0.76, 0.62] },
  ] satisfies Figure[]
  return sceneOutline(candidates, 'Four candidate boxes selected for RoI processing')
}

export function confidence(size: number, spread = 1): Grid {
  return grid(size, size, (i, j) => {
    const x = (i + 0.5) / size
    const y = (j + 0.5) / size
    const peaks = figures.map(({ box: [a, b, c, d] }) =>
      Math.exp(-ellipse(x, y, (a + c) / 2, (b + d) / 2, spread * (c - a) / 2, spread * (d - b) / 2)))
    return Math.max(...peaks)
  })
}

export function instanceMask(): Visual {
  const mask = grid(28, 28, (x, y) => personPixel((x + 0.5) / 28, (y + 0.5) / 28) ? 1 : 0)
  return { kind: 'image', channels: [mask], caption: 'Person mask · 28 × 28 · thresholded' }
}

export function roiCrop(): Visual {
  const [left, top, right, bottom] = person.box
  const channels = streetImage().map((source) => grid(14, 14, (x, y) => {
    const u = left + (right - left) * (x + 0.5) / 14
    const v = top + (bottom - top) * (y + 0.5) / 14
    return at(source, Math.floor(u * source.w), Math.floor(v * source.h))
  }))
  return { kind: 'image', channels, caption: 'Person region at 14 × 14 · visual proxy for its feature crop' }
}

const cells = [
  [0.24, 0.34, 0.105, 0.106], [0.43, 0.31, 0.091, 0.116], [0.63, 0.37, 0.121, 0.083],
  [0.46, 0.53, 0.118, 0.101], [0.68, 0.58, 0.104, 0.127], [0.32, 0.68, 0.112, 0.084],
  [0.82, 0.23, 0.098, 0.078], [0.55, 0.78, 0.083, 0.093],
]

function distance(x: number, y: number) {
  return Math.min(...cells.map(([cx, cy, rx, ry]) => ellipse(x, y, cx, cy, rx, ry)))
}

export function cellImage(): Extract<Visual, { kind: 'image' }> {
  const random = rng(522)
  const size = 144
  const image = grid(size, size, (i, j) => {
    const d = distance(i / size, j / size)
    const rim = 0.29 * Math.exp(-8 * (d - 0.9) ** 2)
    return 0.085 + 0.62 * Math.exp(-3.2 * d) + rim + 0.04 * gauss(random)
  })
  return { kind: 'image', channels: [image], caption: 'Grayscale microscopy tile · reduced preview' }
}

export function semanticMask(): Visual {
  const scale = 388 / 572
  const inset = (1 - scale) / 2
  const size = 112
  const mask = grid(size, size, (i, j) => distance(inset + scale * i / size, inset + scale * j / size) < 0.84 ? 1 : 0)
  return { kind: 'image', channels: [mask], caption: 'Central 388 × 388 tile · cell vs background' }
}

const patterns = [kernels.edgeX, kernels.edgeY, kernels.diag, kernels.laplace]
let dogLuma: Grid | undefined

/** Each preview uses a few real filters and a deterministic mix in place of learned weights. */
export function dogMaps(size: number, channels: number, flavor: 'features' | 'residual' | 'inception' | 'depthwise', caption: string): Visual {
  const input = resize(dogLuma ??= luminance(dogImage()), Math.min(size, 84), Math.min(size, 84))
  const blur = conv(input, kernels.blur)
  const maps = patterns.map((kernel, i) => {
    if (flavor === 'inception') {
      if (i === 0) return input
      if (i === 1) return relu(conv(input, kernels.edgeY))
      if (i === 2) return relu(conv(blur, kernels.edgeX))
      return resize(maxPool(input), input.w, input.h)
    }
    const features = relu(conv(i % 2 ? blur : input, kernel))
    if (flavor === 'residual') return mix([input, features], [1, 0.35])
    return flavor === 'depthwise' ? relu(conv(features, patterns[(i + 1) % patterns.length])) : features
  })
  return { kind: 'maps', maps, total: channels, caption }
}
