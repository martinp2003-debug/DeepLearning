/**
 * Inside view of Embedding, MultiheadAttention, FeedForward and Transformer encoder/decoder layers.
 *
 * Attention (PyTorch nn.MultiheadAttention): in_proj_weight rows [Q | K | V], each E×E;
 *   head_i = softmax(Q_i K_iᵀ / √d_k) V_i with d_k = E / h; output = concat(heads) W_Oᵀ + b_O.
 * Encoder layer (post-norm):  x = norm1(x + SA(x));            x = norm2(x + FFN(x))
 *                (norm_first): x = x + SA(norm1(x));            x = x + FFN(norm2(x))
 * Decoder layer adds masked self-attention and cross-attention (K, V from memory) with norm1..3.
 * nn.Transformer = encoder stack → encoder.norm → memory → decoder stack (fed by the target) → decoder.norm.
 */
import { n } from '../tex'
import { owned, slice, whole } from '../internals'
import type { InternalEdge, InternalGraph, InternalNode, InternalParam, Internals, ParamGroup } from '../types'

const node = (
  id: string,
  label: string,
  kind: InternalNode['kind'],
  shapes: number[][],
  params: InternalParam[] = [],
  formula?: string,
  note?: string,
  extra: Partial<InternalNode> = {},
): InternalNode => ({ id, label, kind, shapes, params, formula, note, ...extra })

/** Look up a ParamGroup by name; the builders only ask for names the layer created. */
type Lookup = (name: string) => ParamGroup | undefined

function req(get: Lookup, name: string): ParamGroup {
  const g = get(name)
  if (!g) throw new Error(`internals: missing parameter ${name}`)
  return g
}

export interface AttentionSpec {
  id: string
  title: string
  /** Param name prefix, e.g. "layers.0.self_attn.". */
  prefix: string
  N: number
  L: number
  /** Key/value length (memory length for cross-attention). */
  S: number
  E: number
  h: number
  masked: boolean
  cross: boolean
}

export function attentionGraph(a: AttentionSpec, get: Lookup): InternalGraph {
  const { N, L, S, E, h } = a
  const dk = E / h
  const W = req(get, `${a.prefix}in_proj_weight`)
  const b = get(`${a.prefix}in_proj_bias`)
  const Wo = req(get, `${a.prefix}out_proj.weight`)
  const bo = get(`${a.prefix}out_proj.bias`)
  const proj = (k: number): InternalParam[] =>
    owned(slice(W, `[${k * E}:${(k + 1) * E}, :]`, [E, E]), b && slice(b, `[${k * E}:${(k + 1) * E}]`, [E]))
  const nodes: InternalNode[] = []
  const edges: InternalEdge[] = []
  const e = (from: string, to: string) => edges.push({ from, to })

  if (a.cross) {
    nodes.push(node('x', 'x (queries)', 'input', [[N, L, E]], [], `x \\in \\mathbb{R}^{N \\times L \\times E}`, 'The decoder stream: it asks the questions.'))
    nodes.push(node('mem', 'memory (keys, values)', 'input', [[N, S, E]], [], `m \\in \\mathbb{R}^{N \\times S \\times E}`, 'The encoder output: what can be looked up.'))
  } else {
    nodes.push(node('x', 'X', 'input', [[N, L, E]], [], `X \\in \\mathbb{R}^{N \\times L \\times E}`, 'One E-dimensional vector per position.'))
  }
  const kvSrc = a.cross ? 'mem' : 'x'
  const bt = (k: string) => (b ? ` + b_${k}` : '')
  const src = a.cross ? 'm' : 'X'
  nodes.push(node('q', 'Q = X·W_Qᵀ' + (b ? ' + b_Q' : ''), 'linear', [[N, L, E]], proj(0), `Q = X W_Q^\\top${bt('Q')},\\ W_Q \\in \\mathbb{R}^{${n(E)} \\times ${n(E)}}`, 'Rows 0…E−1 of in_proj_weight: what each position is looking for.'))
  nodes.push(node('k', `K = ${src}·W_Kᵀ` + (b ? ' + b_K' : ''), 'linear', [[N, S, E]], proj(1), `K = ${src} W_K^\\top${bt('K')}`, 'Rows E…2E−1 of in_proj_weight: what each position offers.'))
  nodes.push(node('v', `V = ${src}·W_Vᵀ` + (b ? ' + b_V' : ''), 'linear', [[N, S, E]], proj(2), `V = ${src} W_V^\\top${bt('V')}`, 'Rows 2E…3E−1 of in_proj_weight: the content that gets mixed.'))
  e('x', 'q'); e(kvSrc, 'k'); e(kvSrc, 'v')
  const split = `reshape (N, L, E) → (N, h, L, d_k): E = ${E} is cut into h = ${h} heads of d_k = ${dk}.`
  nodes.push(node('qh', 'split heads', 'split', [[N, h, L, dk]], [], `Q \\to (N, h, L, d_k),\\ d_k = ${n(E)}/${h} = ${n(dk)}`, split, { heads: h }))
  nodes.push(node('kh', 'split heads', 'split', [[N, h, S, dk]], [], `K \\to (N, h, S, d_k)`, split, { heads: h }))
  nodes.push(node('vh', 'split heads', 'split', [[N, h, S, dk]], [], `V \\to (N, h, S, d_k)`, split, { heads: h }))
  e('q', 'qh'); e('k', 'kh'); e('v', 'vh')
  nodes.push(node('scores', a.masked ? 'Q·Kᵀ/√d_k + mask' : 'Q·Kᵀ / √d_k', 'matmul', [[N, h, L, S]], [],
    `\\frac{Q_i K_i^\\top}{\\sqrt{d_k}}${a.masked ? ' + M' : ''},\\ \\ \\sqrt{d_k} = \\sqrt{${n(dk)}}`,
    a.masked
      ? `One ${L}×${S} score matrix per head; the causal mask M sets future positions to −∞.`
      : `One ${L}×${S} score matrix per head: how much query position i attends to key position j.`,
    { heads: h }))
  e('qh', 'scores'); e('kh', 'scores')
  nodes.push(node('softmax', 'softmax (over keys)', 'softmax', [[N, h, L, S]], [], 'A = \\operatorname{softmax}_j(\\cdot)', 'Each row becomes weights that sum to 1.', { heads: h }))
  e('scores', 'softmax')
  nodes.push(node('av', 'A·V', 'matmul', [[N, h, L, dk]], [], 'head_i = A_i V_i', 'Weighted average of the value vectors, per head.', { heads: h }))
  e('softmax', 'av'); e('vh', 'av')
  nodes.push(node('concat', 'concat heads', 'concat', [[N, L, E]], [], `\\operatorname{concat}(head_1, \\dots, head_{${h}}),\\ ${h} \\cdot ${n(dk)} = ${n(E)}`, 'Put the h heads side by side again: back to E.'))
  e('av', 'concat')
  nodes.push(node('out', 'out_proj', 'linear', [[N, L, E]], owned(whole(Wo), bo && whole(bo)), `Y = \\text{concat}\\, W_O^\\top${bo ? ' + b_O' : ''},\\ W_O \\in \\mathbb{R}^{${n(E)} \\times ${n(E)}}`, 'Mixes the information of the heads.'))
  e('concat', 'out')
  nodes.push(node('y', 'output', 'output', [[N, L, E]], [], 'Y \\in \\mathbb{R}^{N \\times L \\times E}', 'Same shape as the input.'))
  e('out', 'y')

  const scoreElements = N * h * L * S
  return {
    id: a.id,
    title: a.title,
    subtitle: a.cross ? `Q from the decoder, K and V from memory (S = ${S})` : a.masked ? 'causal: position i only sees positions ≤ i' : undefined,
    nodes,
    edges,
    repeat: 1,
    facts: [
      { label: 'Head size', tex: `d_k = E / h = ${n(E)} / ${h} = ${n(dk)}` },
      { label: 'Attention matrix', tex: `N \\cdot h \\cdot L \\cdot S = ${n(N)} \\cdot ${h} \\cdot ${n(L)} \\cdot ${n(S)} = ${n(scoreElements)}` },
    ],
    attention: { heads: h, dk, embed: E, queryLength: L, keyLength: S, scoreShape: [N, h, L, S], scoreElements, masked: a.masked, cross: a.cross },
  }
}

export interface FfnSpec {
  id: string
  title: string
  /** e.g. "linear" → linear1 / linear2, or "layers.0.linear". */
  prefix: string
  N: number
  L: number
  E: number
  F: number
  activation: string
}

export function ffnGraph(f: FfnSpec, get: Lookup): InternalGraph {
  const { N, L, E, F } = f
  const w1 = req(get, `${f.prefix}1.weight`)
  const b1 = get(`${f.prefix}1.bias`)
  const w2 = req(get, `${f.prefix}2.weight`)
  const b2 = get(`${f.prefix}2.bias`)
  const act = f.activation === 'gelu' ? 'GELU' : 'ReLU'
  return {
    id: f.id,
    title: f.title,
    subtitle: 'applied to every position independently',
    nodes: [
      node('x', 'x', 'input', [[N, L, E]], [], `x \\in \\mathbb{R}^{N \\times L \\times E}`),
      node('l1', 'linear1 (E → F)', 'linear', [[N, L, F]], owned(whole(w1), b1 && whole(b1)), `x W_1^\\top${b1 ? ' + b_1' : ''},\\ W_1 \\in \\mathbb{R}^{${n(F)} \\times ${n(E)}}`, `Expand each vector from E = ${E} to F = ${F}.`),
      node('act', act, 'activation', [[N, L, F]], [], `\\operatorname{${act}}(\\cdot)`, 'Non-linearity, element-wise. Dropout (training only) has no parameters.'),
      node('l2', 'linear2 (F → E)', 'linear', [[N, L, E]], owned(whole(w2), b2 && whole(b2)), `h W_2^\\top${b2 ? ' + b_2' : ''},\\ W_2 \\in \\mathbb{R}^{${n(E)} \\times ${n(F)}}`, `Project back from F = ${F} to E = ${E}.`),
      node('y', 'output', 'output', [[N, L, E]], [], 'y \\in \\mathbb{R}^{N \\times L \\times E}'),
    ],
    edges: [{ from: 'x', to: 'l1' }, { from: 'l1', to: 'act' }, { from: 'act', to: 'l2' }, { from: 'l2', to: 'y' }],
    repeat: 1,
    facts: [{ label: 'Hidden size', tex: `E \\to F \\to E:\\ ${n(E)} \\to ${n(F)} \\to ${n(E)}` }],
  }
}

/** Build a graph of a (possibly repeated) Transformer encoder/decoder layer. */
export interface StackSpec {
  decoder: boolean
  /** Param name prefix of the stack, e.g. "encoder." inside nn.Transformer. Default "". */
  prefix?: string
  N: number
  L: number
  /** Memory length of the decoder cross-attention. Undefined = no separate memory input, S = L assumed. */
  S?: number
  E: number
  h: number
  F: number
  activation: string
  normFirst: boolean
  numLayers: number
}

export function stackInternals(s: StackSpec, get: Lookup): Internals {
  return { graphs: [stackLayerGraph(s, get)] }
}

const layerNorm = (id: string, label: string, shape: number[], prefix: string, get: Lookup): InternalNode => {
  const b = get(`${prefix}.bias`)
  return node(id, label, 'norm', [shape], owned(whole(req(get, `${prefix}.weight`)), b && whole(b)),
    `\\gamma \\odot \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}${b ? ' + \\beta' : ''}`,
    b ? 'Normalize each position over its E features; γ and β (size E each) are learned.' : 'Normalize each position over its E features; γ (size E) is learned, no β because bias = False.')
}

/** One encoder/decoder layer, repeated `numLayers` times. */
function stackLayerGraph(s: StackSpec, get: Lookup): InternalGraph {
  const { N, L, E } = s
  const S = s.S ?? L
  const pre = `${s.prefix ?? ''}layers.0.`
  const sub = (id: string, label: string, g: InternalGraph, note: string): InternalNode =>
    node(id, label, 'block', [[N, L, E]], [], undefined, note, { detail: g })
  const norm = (id: string, i: number): InternalNode => layerNorm(id, `LayerNorm (norm${i})`, [N, L, E], `${pre}norm${i}`, get)
  const add = (id: string): InternalNode =>
    node(id, '+ residual', 'residual', [[N, L, E]], [], 'x + \\operatorname{Sublayer}(\\cdot)', 'Skip connection: add the block input back (dropout before it in training).')

  const sa = attentionGraph({ id: 'self_attn', title: s.decoder ? 'Masked self-attention' : 'Self-attention', prefix: `${pre}self_attn.`, N, L, S: L, E, h: s.h, masked: s.decoder, cross: false }, get)
  const ffn = ffnGraph({ id: 'ffn', title: 'Feed-forward network', prefix: `${pre}linear`, N, L, E, F: s.F, activation: s.activation }, get)
  const blocks: { node: InternalNode; extraIn?: string }[] = [
    { node: sub('sa', s.decoder ? 'masked self-attention' : 'self-attention', sa, `${s.h} heads attend over the ${L} positions.`) },
  ]
  if (s.decoder) {
    const ca = attentionGraph({ id: 'cross_attn', title: 'Cross-attention', prefix: `${pre}multihead_attn.`, N, L, S, E, h: s.h, masked: false, cross: true }, get)
    blocks.push({ node: sub('ca', 'cross-attention', ca, 'Queries from the decoder, keys and values from the encoder memory.'), extraIn: 'mem' })
  }
  blocks.push({ node: sub('ffn', 'feed-forward', ffn, `E → F → E per position (F = ${s.F}).`) })

  const nodes: InternalNode[] = [node('x', 'x', 'input', [[N, L, E]], [], 'x \\in \\mathbb{R}^{N \\times L \\times E}', 'Input of this layer (output of the previous one).')]
  if (s.decoder) nodes.push(node('mem', 'memory', 'input', [[N, S, E]], [], 'm \\in \\mathbb{R}^{N \\times S \\times E}',
    s.S === undefined ? 'Encoder output. This layer has no separate memory input: S = L is assumed.' : `Encoder output (S = ${S} source positions). Every decoder layer reads the same memory.`))
  const edges: InternalEdge[] = []
  let cur = 'x'
  blocks.forEach((b, i) => {
    const k = i + 1
    const nn = norm(`norm${k}`, k)
    const ad = add(`add${k}`)
    const residualFrom = cur
    if (s.normFirst) {
      nodes.push(nn, b.node, ad)
      edges.push({ from: cur, to: nn.id }, { from: nn.id, to: b.node.id }, { from: b.node.id, to: ad.id }, { from: residualFrom, to: ad.id, kind: 'residual' })
      cur = ad.id
    } else {
      nodes.push(b.node, ad, nn)
      edges.push({ from: cur, to: b.node.id }, { from: b.node.id, to: ad.id }, { from: residualFrom, to: ad.id, kind: 'residual' }, { from: ad.id, to: nn.id })
      cur = nn.id
    }
    if (b.extraIn) edges.push({ from: b.extraIn, to: b.node.id })
  })
  nodes.push(node('y', 'output', 'output', [[N, L, E]], [], 'y \\in \\mathbb{R}^{N \\times L \\times E}', s.numLayers > 1 ? 'Feeds the next layer; the last one is the stack output.' : 'Output of the stack.'))
  edges.push({ from: cur, to: 'y' })

  const kind = s.decoder ? 'Decoder' : 'Encoder'
  return {
    id: 'layer',
    title: `Transformer${kind}Layer`,
    subtitle: s.normFirst ? 'norm_first = True (pre-norm): LayerNorm before each block' : 'norm_first = False (post-norm): LayerNorm after each residual',
    nodes,
    edges,
    repeat: s.numLayers,
    repeatLabel: s.numLayers > 1 ? `× ${s.numLayers} layers (same structure, own weights)` : undefined,
    facts: [
      { label: 'Shape preserved', tex: `(N, L, E) = (${n(N)}, ${n(L)}, ${n(E)})` },
      { label: 'Head size', tex: `d_k = E / h = ${n(E)} / ${s.h} = ${n(E / s.h)}` },
    ],
  }
}

export interface TransformerSpec {
  N: number
  /** Source length. */
  S: number
  /** Target length. */
  T: number
  E: number
  h: number
  F: number
  activation: string
  normFirst: boolean
  encoderLayers: number
  decoderLayers: number
}

/** Inside nn.Transformer: both stacks are `block` nodes whose detail graph repeats × num layers. */
export function transformerInternals(t: TransformerSpec, get: Lookup): Internals {
  const { N, S, T, E } = t
  const common = { N, E, h: t.h, F: t.F, activation: t.activation, normFirst: t.normFirst }
  const enc = stackLayerGraph({ ...common, decoder: false, prefix: 'encoder.', L: S, numLayers: t.encoderLayers }, get)
  const dec = stackLayerGraph({ ...common, decoder: true, prefix: 'decoder.', L: T, S, numLayers: t.decoderLayers }, get)
  const src = [N, S, E]
  const tgt = [N, T, E]
  const copies = (k: number) => (k > 1 ? ` (${k} layers with the same structure and their own weights)` : '')
  return {
    graphs: [
      {
        id: 'transformer',
        title: 'Transformer (Encoder–Decoder)',
        subtitle: 'the encoder reads the source once; every decoder layer looks at its output',
        nodes: [
          node('src', 'source (embedded)', 'input', [src], [], 'src \\in \\mathbb{R}^{N \\times S \\times E}', 'Output of the previous layer: embedded source tokens, usually with positional encoding.'),
          node('encoder', `Encoder × ${t.encoderLayers}`, 'block', [src], [], 'x_{l+1} = \\operatorname{EncoderLayer}_l(x_l)', `Self-attention and feed-forward over the ${S} source positions${copies(t.encoderLayers)}.`, { detail: enc }),
          layerNorm('encoder_norm', 'LayerNorm (encoder)', src, 'encoder.norm', get),
          node('memory', 'memory', 'output', [src], [], 'm \\in \\mathbb{R}^{N \\times S \\times E}', 'Final encoder output. It gives the keys and values of the cross-attention in every decoder layer.'),
          node('tgt', 'target (embedded)', 'input', [tgt], [], 'tgt \\in \\mathbb{R}^{N \\times T \\times E}', 'Second input: the target tokens, shifted right and already embedded. The target embedding is not part of nn.Transformer, so its V × E parameters are not counted here.'),
          node('decoder', `Decoder × ${t.decoderLayers}`, 'block', [tgt], [], 'y_{l+1} = \\operatorname{DecoderLayer}_l(y_l, m)', `Masked self-attention over the ${T} target positions, cross-attention to the memory, then feed-forward${copies(t.decoderLayers)}.`, { detail: dec }),
          layerNorm('decoder_norm', 'LayerNorm (decoder)', tgt, 'decoder.norm', get),
          node('y', 'output', 'output', [tgt], [], 'y \\in \\mathbb{R}^{N \\times T \\times E}', 'One vector per target position. A Linear layer then maps it to vocabulary scores.'),
        ],
        edges: [
          { from: 'src', to: 'encoder' },
          { from: 'encoder', to: 'encoder_norm' },
          { from: 'encoder_norm', to: 'memory' },
          { from: 'tgt', to: 'decoder' },
          { from: 'memory', to: 'decoder', label: 'K, V (cross-attention)' },
          { from: 'decoder', to: 'decoder_norm' },
          { from: 'decoder_norm', to: 'y' },
        ],
        repeat: 1,
        facts: [
          { label: 'Source length', tex: `S = ${n(S)}` },
          { label: 'Target length', tex: `T = ${n(T)}` },
          { label: 'Head size', tex: `d_k = E / h = ${n(E)} / ${t.h} = ${n(E / t.h)}` },
        ],
      },
    ],
  }
}

export function mhaInternals(N: number, L: number, E: number, h: number, get: Lookup): Internals {
  return { graphs: [attentionGraph({ id: 'mha', title: 'Multi-head attention', prefix: '', N, L, S: L, E, h, masked: false, cross: false }, get)] }
}

export function ffnInternals(N: number, L: number, E: number, F: number, activation: string, get: Lookup): Internals {
  return { graphs: [ffnGraph({ id: 'ffn', title: 'Feed-forward network', prefix: 'linear', N, L, E, F, activation }, get)] }
}

export function embeddingInternals(N: number, L: number, V: number, E: number, table: ParamGroup): Internals {
  return {
    graphs: [
      {
        id: 'embedding',
        title: 'Embedding lookup',
        nodes: [
          node('ids', 'token ids', 'input', [[N, L]], [], `\\text{ids} \\in \\{0, \\dots, ${n(V - 1)}\\}^{N \\times L}`, 'Integers, one per position: no features yet.'),
          node('lookup', 'table[ids]', 'lookup', [[N, L, E]], [whole(table)], `y_{n,t} = W[\\text{ids}_{n,t}],\\ W \\in \\mathbb{R}^{${n(V)} \\times ${n(E)}}`, 'Each id selects one row of the table (no multiplication, just indexing).'),
          node('y', 'vectors', 'output', [[N, L, E]], [], `y \\in \\mathbb{R}^{N \\times L \\times ${n(E)}}`, 'A new last dimension E appears.'),
        ],
        edges: [{ from: 'ids', to: 'lookup' }, { from: 'lookup', to: 'y' }],
        repeat: 1,
        facts: [{ label: 'Table', tex: `V \\times E = ${n(V)} \\times ${n(E)} = ${n(V * E)}` }],
      },
    ],
  }
}
