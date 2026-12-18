/** Search of the "Add a layer" dialog. Pure, unit-tested. */
import { getLayerDef, parseParams, type LayerDef } from '@/engine'
import { CATEGORY_ORDER, categoryKey, orderInGroup } from './categories'
import type { DraftLayer } from './draft'

/** Names students bring from Keras or lecture notes. */
const ALIASES: Record<string, string> = {
  Linear: 'dense fc fully connected mlp perceptron',
  Conv2d: 'cnn convolution',
  ConvTranspose2d: 'deconvolution upsampling',
  AdaptiveAvgPool2d: 'global average pooling gap',
  Flatten: 'view',
  Reshape: 'view',
  MultiheadAttention: 'mha self attention',
  FeedForward: 'ffn mlp',
  Embedding: 'tokens vocabulary',
  PositionalEncoding: 'position embedding sinusoidal',
  Transformer: 'seq2seq encoder decoder attention is all you need translation',
  LSTM: 'bilstm recurrent',
  GRU: 'recurrent',
  RNN: 'recurrent',
}

const squash = (s: string) => s.toLowerCase().replace(/[\s_-]+/g, '')

/**
 * Rank of the tensor a new last layer would receive, read from the draft without computing shapes.
 * Only used to order suggestions, so a wrong guess is harmless.
 */
export function guessRank(inputRank: number, layers: DraftLayer[]): number {
  return layers.reduce((rank, l) => {
    const def = getLayerDef(l.type)
    if (!def) return rank
    const p = parseParams(def, l.params).params
    if (l.type === 'Flatten') return 2
    if (l.type === 'Embedding') return 3
    if (l.type === 'Reshape') return 1 + (Array.isArray(p.shape) ? p.shape.length : 1)
    if (p.return_sequences === false) return 2
    return rank
  }, inputRank)
}

/** Does this layer accept a tensor of that rank? Layers without a fixed rank always do. */
export function fitsRank(type: string, rank: number): boolean {
  const dims = /([123])d$/.exec(type)
  if (dims) return Number(dims[1]) + 2 === rank || (type === 'BatchNorm1d' && rank === 2)
  if (type === 'Embedding') return rank === 2
  const cat = getLayerDef(type)?.category
  return cat === 'recurrent' || cat === 'transformer' ? rank === 3 : true
}

/** Matching layers, best first. With an empty query: every layer, grouped by category. */
export function searchLayers(defs: LayerDef[], query: string, rank: number): LayerDef[] {
  const q = squash(query)
  const misfit = (d: LayerDef) => (fitsRank(d.type, rank) ? 0 : 1)
  const group = (d: LayerDef) => CATEGORY_ORDER.indexOf(categoryKey(d.type))
  if (!q) return [...defs].sort((a, b) => group(a) - group(b) || misfit(a) - misfit(b) || orderInGroup(a.type) - orderInGroup(b.type))
  const score = (d: LayerDef): number => {
    const type = squash(d.type)
    if (type === q) return 0
    if (type.startsWith(q)) return 1
    if (type.includes(q)) return 2
    if (squash(ALIASES[d.type] ?? '').includes(q)) return 3
    return squash(`${d.label} ${d.description}`).includes(q) ? 4 : Infinity
  }
  return defs
    .map((d) => ({ d, s: score(d) }))
    .filter((x) => x.s < Infinity)
    .sort((a, b) => (a.s === 0 ? 0 : 1) - (b.s === 0 ? 0 : 1) || misfit(a.d) - misfit(b.d) || a.s - b.s)
    .map((x) => x.d)
}
