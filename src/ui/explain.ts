/** Extra lines of the explanation that compare or define, rather than derive. Pure. */
import { fmt, shapeStr, type Framework, type LayerResult } from '@/engine'
import type { LayerFigures } from './draft'

/** Meaning of the symbols used in the formulas, as [TeX symbol, field or tensor dimension]. */
export function symbolsFor(type: string): [string, string][] {
  const window: [string, string][] = [
    ['k', 'kernel_size'],
    ['s', 'stride'],
    ['p', 'padding'],
  ]
  if (/^Conv/.test(type)) return [...window, ['d', 'dilation'], ['g', 'groups'], ['C_{out}', 'out_channels'], ['C_{in}', 'input channels']]
  if (/^MaxPool/.test(type)) return [...window, ['d', 'dilation']]
  if (/^AvgPool/.test(type)) return [...window, ['d', '1 (no dilation)']]
  if (type === 'Linear') return [['F', 'last input dimension'], ['\\text{out}', 'out_features']]
  if (/^(RNN|LSTM|GRU)$/.test(type))
    return [['F', 'input features'], ['H', 'hidden_size'], ['D', '2 if bidirectional, else 1'], ['I', 'input size of the layer'], ['G', 'gates']]
  if (type === 'Embedding') return [['V', 'num_embeddings'], ['E', 'embedding_dim'], ['L', 'sequence length']]
  if (type === 'MultiheadAttention') return [['E', 'last input dimension'], ['h', 'num_heads'], ['d_k', 'features per head']]
  if (type === 'PositionalEncoding') return [['L', 'sequence length'], ['L_{max}', 'max_len'], ['E', 'last input dimension'], ['pos', 'position in the sequence'], ['i', 'index of the sin/cos pair']]
  if (type === 'Transformer')
    return [['S', 'source length'], ['T', 'target length (tgt_len)'], ['E', 'last input dimension'], ['h', 'nhead'], ['d_k', 'features per head'], ['F', 'dim_feedforward']]
  if (/^Transformer/.test(type)) return [['E', 'last input dimension'], ['h', 'nhead'], ['d_k', 'features per head'], ['F', 'dim_feedforward']]
  if (type === 'FeedForward') return [['E', 'last input dimension'], ['F', 'dim_feedforward']]
  return []
}

/** "Before your last change: (…) · … params", or null when nothing visible changed. */
export function changeNote(now: LayerFigures, before: LayerFigures | undefined): string | null {
  if (!before || !now.output) return null
  const shape = shapeStr(before.output) !== shapeStr(now.output)
  const params = before.trainable !== now.trainable
  if (!shape && !params) return null
  const parts = [
    shape ? `output ${shapeStr(before.output)} → ${shapeStr(now.output)}` : null,
    params ? `parameters ${fmt(before.trainable)} → ${fmt(now.trainable)}` : null,
  ]
  return parts.filter(Boolean).join(' · ')
}

/** Why the other framework counts differently, or null when both agree. */
export function frameworkNote(l: LayerResult, other: LayerFigures | undefined, framework: Framework): string | null {
  if (!other || !l.output || other.trainable === l.trainable) return null
  const name = framework === 'pytorch' ? 'Keras' : 'PyTorch'
  const diff = other.trainable - l.trainable
  const count = `${name} counts ${fmt(other.trainable)} parameters here, ${fmt(Math.abs(diff))} ${diff > 0 ? 'more' : 'fewer'}.`
  const isRnn = /^(RNN|LSTM|GRU)$/.test(l.type)
  return isRnn ? `${count} PyTorch keeps two bias vectors per cell (b_ih for the input, b_hh for the hidden state); Keras adds a single one. The weights are the same.` : count
}
