/**
 * Splits the parameters of an inside-view node into trainable weights, frozen weights and buffers,
 * so that the Inside view agrees with the Results table (which never sums them into one figure).
 * Pure: no React, no DOM.
 */
import { fmt, type InternalGraph, type InternalNode } from '@/engine'

export interface ParamSplit {
  /** Weights updated by the optimiser. */
  trainable: number
  /** Weights that exist but are locked (ControlNet's U-Net). */
  frozen: number
  /** Non-learned state: BatchNorm running_mean / running_var. */
  buffers: number
}

const ZERO: ParamSplit = { trainable: 0, frozen: 0, buffers: 0 }
export const isBufferName = (name: string): boolean => BUFFER_RE.test(name)
const BUFFER_RE = /(^|\.)(running_mean|running_var|num_batches_tracked)$|(^|\.)noise_const$/
/** Nodes under a "locked …" block belong to a frozen network. */
const LOCKED_RE = /^locked/

const add = (a: ParamSplit, b: ParamSplit, k = 1): ParamSplit => ({
  trainable: a.trainable + k * b.trainable,
  frozen: a.frozen + k * b.frozen,
  buffers: a.buffers + k * b.buffers,
})

export function nodeSplit(node: InternalNode, frozen = false): ParamSplit {
  const locked = frozen || LOCKED_RE.test(node.id)
  let out = ZERO
  for (const p of node.params) {
    out = BUFFER_RE.test(p.name) ? add(out, { ...ZERO, buffers: p.count }) : add(out, locked ? { ...ZERO, frozen: p.count } : { ...ZERO, trainable: p.count })
  }
  return node.detail ? add(out, graphSplit(node.detail, locked)) : out
}

/** All copies of a graph: repeat × Σ nodes. */
export function graphSplit(graph: InternalGraph, frozen = false): ParamSplit {
  return graph.nodes.reduce((a, n) => add(a, nodeSplit(n, frozen), graph.repeat), ZERO)
}

/** "75 008 params + 1 280 buffers" · "361.3M params + 859.5M frozen"; null when there is nothing. */
export function splitText(s: ParamSplit, unit = 'params'): string | null {
  const parts: string[] = []
  if (s.trainable > 0) parts.push(`${fmt(s.trainable)} ${s.trainable === 1 ? unit.replace(/s$/, '') : unit}`)
  if (s.frozen > 0) parts.push(`${fmt(s.frozen)} frozen`)
  if (s.buffers > 0) parts.push(`${fmt(s.buffers)} ${s.buffers === 1 ? 'buffer' : 'buffers'}`)
  return parts.length ? parts.join(' + ') : null
}

/** "10.5M", "139.9M", "4 352": compact count for diagrams where space is tight. */
export function compact(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e4) return `${(n / 1e3).toFixed(1)}k`
  return fmt(n)
}

/** Like splitText, with compact counts and the short "buf". */
export function splitTextCompact(s: ParamSplit): string | null {
  const parts: string[] = []
  if (s.trainable > 0) parts.push(compact(s.trainable))
  if (s.frozen > 0) parts.push(`${compact(s.frozen)} frozen`)
  if (s.buffers > 0) parts.push(`${compact(s.buffers)} buf`)
  return parts.length ? parts.join(' + ') : null
}
