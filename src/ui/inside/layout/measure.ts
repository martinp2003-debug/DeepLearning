import { type InternalNode, fmt } from '@/engine'
import { nodeSplit } from '../paramSplit'
import { visibleLength } from '../text'

const LABEL_CH = 8.2 // handwritten 15px

const MONO_CH = 6.9 // monospace 11.5px

export const SLICE_OFFSET = 5

/** "(32, 64)", or "4 × (32, 64)" when a node outputs several equal tensors. */
export function shapesText(shapes: number[][]): string {
  const strs = shapes.map((s) => `(${s.join(', ')})`)
  if (strs.length > 1 && strs.every((s) => s === strs[0])) return `${strs.length} × ${strs[0]}`
  return strs.join(' ')
}

/** "θ 33 024" when the node owns parameters (detail graphs included); buffers / frozen weights are named apart. */
export function paramText(node: InternalNode): string | null {
  const s = nodeSplit(node)
  if (s.trainable + s.frozen + s.buffers === 0) return null
  const parts = [s.trainable > 0 ? `θ ${fmt(s.trainable)}` : null, s.frozen > 0 ? `${s.trainable > 0 ? '+ ' : 'θ '}${fmt(s.frozen)} frozen` : null, s.buffers > 0 ? `${s.trainable + s.frozen > 0 ? '+ ' : ''}${fmt(s.buffers)} buf` : null]
  return parts.filter(Boolean).join(' ')
}

/** "from layer 0" caption on a stacked recurrent layer's input node. */
export function inputSourceText(node: InternalNode): string | null {
  const m = node.id === 'x' ? /^h_t\^\((\d+)\)$/.exec(node.label) : null
  return m ? `from layer ${m[1]}` : null
}

export function measureNode(node: InternalNode): { w: number; h: number } {
  const pt = paramText(node)
  const src = inputSourceText(node)
  const text = Math.max(visibleLength(node.label) * LABEL_CH, shapesText(node.shapes).length * MONO_CH, (pt?.length ?? 0) * MONO_CH, (src?.length ?? 0) * MONO_CH)
  const slices = (node.heads ?? node.channelGroups ?? 1) > 1 ? 2 * SLICE_OFFSET : 0
  const w = Math.round(Math.max(node.kind === 'block' ? 150 : 104, text + 26)) + slices
  const h = 50 + (pt || src || slices ? 16 : 0) + (node.kind === 'block' ? 6 : 0) + slices + (node.spatial ? 44 : 0)
  return { w, h }
}
