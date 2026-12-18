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
import { node, owned, req, slice, whole, type Lookup } from '../internals'
import type { InternalEdge, InternalGraph, InternalNode, InternalParam, Internals, ParamGroup } from '../types'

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
    nodes.push(node('x', 'x (queries)', 'input', [[N, L, E]], [], `x \\in \\mathbb{R}^{N \\times L \\times E}`, 'The sequence being written by the decoder. Each of its positions will search the memory for useful information.'))
    nodes.push(node('mem', 'memory (keys, values)', 'input', [[N, S, E]], [], `m \\in \\mathbb{R}^{N \\times S \\times E}`, 'The output of the encoder, one vector per source position. The decoder can look up any of them.'))
  } else {
    nodes.push(node('x', 'X', 'input', [[N, L, E]], [], `X \\in \\mathbb{R}^{N \\times L \\times E}`, 'The sequence: L positions (words, for example), each described by a vector of E numbers.'))
  }
  const tensor = W.name.slice(a.prefix.length)
  const kvSrc = a.cross ? 'mem' : 'x'
  const bt = (k: string) => (b ? ` + b_${k}` : '')
  const src = a.cross ? 'm' : 'X'
  nodes.push(node('q', 'Q = X·W_Qᵀ' + (b ? ' + b_Q' : ''), 'linear', [[N, L, E]], proj(0), `Q = X W_Q^\\top${bt('Q')},\\ W_Q \\in \\mathbb{R}^{${n(E)} \\times ${n(E)}}`, `The query of each position: what it is looking for in the others. PyTorch stores the three matrices in one tensor, and this one is rows 0 to E − 1 of ${tensor}.`))
  nodes.push(node('k', `K = ${src}·W_Kᵀ` + (b ? ' + b_K' : ''), 'linear', [[N, S, E]], proj(1), `K = ${src} W_K^\\top${bt('K')}`, `The key of each position: a description that the queries are compared with. Its matrix is rows E to 2E − 1 of ${tensor}.`))
  nodes.push(node('v', `V = ${src}·W_Vᵀ` + (b ? ' + b_V' : ''), 'linear', [[N, S, E]], proj(2), `V = ${src} W_V^\\top${bt('V')}`, `The value of each position: the content it passes on to the positions that attend to it. Its matrix is rows 2E to 3E − 1 of ${tensor}.`))
  e('x', 'q'); e(kvSrc, 'k'); e(kvSrc, 'v')
  const split = `The E = ${E} features are cut into h = ${h} parts of d_k = ${dk}. Each head works on its own part, so it can learn its own kind of relation. This is only a reshape.`
  nodes.push(node('qh', 'split heads', 'split', [[N, h, L, dk]], [], `Q \\to (N, h, L, d_k),\\ d_k = ${n(E)}/${h} = ${n(dk)}`, split, { heads: h }))
  nodes.push(node('kh', 'split heads', 'split', [[N, h, S, dk]], [], `K \\to (N, h, S, d_k)`, split, { heads: h }))
  nodes.push(node('vh', 'split heads', 'split', [[N, h, S, dk]], [], `V \\to (N, h, S, d_k)`, split, { heads: h }))
  e('q', 'qh'); e('k', 'kh'); e('v', 'vh')
  nodes.push(node('scores', a.masked ? 'Q·Kᵀ/√d_k + mask' : 'Q·Kᵀ / √d_k', 'matmul', [[N, h, L, S]], [],
    `\\frac{Q_i K_i^\\top}{\\sqrt{d_k}}${a.masked ? ' + M' : ''},\\ \\ \\sqrt{d_k} = \\sqrt{${n(dk)}}`,
    a.masked
      ? `Each head compares every query with every key and fills a ${L} × ${S} table of scores. The causal mask M sets the scores of future positions to −∞, so a position cannot see the words it must predict.`
      : `Each head compares every query i with every key j and fills a ${L} × ${S} table of scores. Dividing by √d_k keeps the scores moderate; otherwise softmax would put all the weight on one position.`,
    { heads: h }))
  e('qh', 'scores'); e('kh', 'scores')
  nodes.push(node('softmax', 'softmax (over keys)', 'softmax', [[N, h, L, S]], [], 'A = \\operatorname{softmax}_j(\\cdot)', 'Turns the scores of each query into positive weights that sum to 1: how its attention is shared between the positions.', { heads: h }))
  e('scores', 'softmax')
  nodes.push(node('av', 'A·V', 'matmul', [[N, h, L, dk]], [], 'head_i = A_i V_i', 'Each position receives the average of all values, weighted by its attention weights. This is the step where information moves between positions.', { heads: h }))
  e('softmax', 'av'); e('vh', 'av')
  nodes.push(node('concat', 'concat heads', 'concat', [[N, L, E]], [], `\\operatorname{concat}(head_1, \\dots, head_{${h}}),\\ ${h} \\cdot ${n(dk)} = ${n(E)}`, 'Places the results of the h heads side by side, which gives back E features per position.'))
  e('av', 'concat')
  nodes.push(node('out', 'out_proj', 'linear', [[N, L, E]], owned(whole(Wo), bo && whole(bo)), `Y = \\text{concat}\\, W_O^\\top${bo ? ' + b_O' : ''},\\ W_O \\in \\mathbb{R}^{${n(E)} \\times ${n(E)}}`, 'One learned matrix that combines what the separate heads found.'))
  e('concat', 'out')
  nodes.push(node('y', 'output', 'output', [[N, L, E]], [], 'Y \\in \\mathbb{R}^{N \\times L \\times E}', 'The same shape as the input, but each vector now also contains information from the positions it attended to.'))
  e('out', 'y')

  const scoreElements = N * h * L * S
  return {
    id: a.id,
    title: a.title,
    subtitle: a.cross ? `The decoder consults the source. Each of its ${L} positions asks a question (query), compares it with the ${S} source positions (keys), and receives a mix of their content (values).` : a.masked ? 'Each position gathers information from itself and the positions before it. The future is hidden, because at generation time those words do not exist yet.' : 'Every position looks at all the others and decides which ones matter to it. It sends a query, compares it with the keys of the others, and receives a weighted mix of their values. Several heads do this in parallel.',
    nodes,
    edges,
    repeat: 1,
    facts: [
      { label: 'Head size', tex: `d_k = E / h = ${n(E)} / ${h} = ${n(dk)}`, note: 'The heads share the E features, so more heads do not add parameters.' },
      { label: 'Attention scores', tex: `N \\cdot h \\cdot L \\cdot S = ${n(N)} \\cdot ${h} \\cdot ${n(L)} \\cdot ${n(S)} = ${n(scoreElements)}`, note: 'One score per image or sentence, per head and per pair (query, key). With S = L, doubling the length multiplies this memory by 4.' },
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
    subtitle: 'Attention mixes the positions; this network then processes each one separately, with the same weights everywhere. It widens the vector, applies a non-linearity, and returns to the original size.',
    nodes: [
      node('x', 'x', 'input', [[N, L, E]], [], `x \\in \\mathbb{R}^{N \\times L \\times E}`, 'One vector of size E per position.'),
      node('l1', 'linear1 (E → F)', 'linear', [[N, L, F]], owned(whole(w1), b1 && whole(b1)), `x W_1^\\top${b1 ? ' + b_1' : ''},\\ W_1 \\in \\mathbb{R}^{${n(F)} \\times ${n(E)}}`, `Widens each vector from E = ${E} to F = ${F} features, to give the next step more combinations to work with.`),
      node('act', act, 'activation', [[N, L, F]], [], `\\operatorname{${act}}(\\cdot)`, 'The non-linearity. Without it, the two linear layers would be equivalent to a single one. Dropout follows during training and has no parameters.'),
      node('l2', 'linear2 (F → E)', 'linear', [[N, L, E]], owned(whole(w2), b2 && whole(b2)), `h W_2^\\top${b2 ? ' + b_2' : ''},\\ W_2 \\in \\mathbb{R}^{${n(E)} \\times ${n(F)}}`, `Returns from F = ${F} to E = ${E} features, so the result can be added to the input.`),
      node('y', 'output', 'output', [[N, L, E]], [], 'y \\in \\mathbb{R}^{N \\times L \\times E}', 'The same shape as the input. No information has moved between positions.'),
    ],
    edges: [{ from: 'x', to: 'l1' }, { from: 'l1', to: 'act' }, { from: 'act', to: 'l2' }, { from: 'l2', to: 'y' }],
    repeat: 1,
    facts: [{ label: 'Width', tex: `${n(E)} \\to ${n(F)} \\to ${n(E)}`, note: 'E → F → E. F is usually 4 × E, and this block often holds most of the parameters of a layer.' }],
  }
}

/** Build a graph of a (possibly repeated) Transformer encoder/decoder layer. */
export interface StackSpec {
  decoder: boolean
  /** Decoder only: include cross-attention + norm3 (PyTorch default). false = GPT-style decoder-only block. Default true. */
  cross?: boolean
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
    b ? 'Rescales the vector of each position to mean 0 and variance 1, which keeps training stable. A learned scale γ and shift β, one per feature, then let the network adjust it.' : 'Rescales the vector of each position to mean 0 and variance 1, which keeps training stable. A learned scale γ follows; there is no shift β because bias = False.')
}

/** One encoder/decoder layer, repeated `numLayers` times. */
function stackLayerGraph(s: StackSpec, get: Lookup): InternalGraph {
  const { N, L, E } = s
  const cross = s.decoder && s.cross !== false
  const S = s.S ?? L
  const pre = `${s.prefix ?? ''}layers.0.`
  const sub = (id: string, label: string, g: InternalGraph, note: string): InternalNode =>
    node(id, label, 'block', [[N, L, E]], [], undefined, note, { detail: g })
  const norm = (id: string, i: number): InternalNode => layerNorm(id, `LayerNorm (norm${i})`, [N, L, E], `${pre}norm${i}`, get)
  const add = (id: string): InternalNode =>
    node(id, '+ residual', 'residual', [[N, L, E]], [], 'x + \\operatorname{Sublayer}(\\cdot)', 'Adds the input of the block to its result. The block only learns a correction, and gradients reach the first layers directly. During training, dropout is applied just before the sum.')

  const sa = attentionGraph({ id: 'self_attn', title: s.decoder ? 'Masked self-attention' : 'Self-attention', prefix: `${pre}self_attn.`, N, L, S: L, E, h: s.h, masked: s.decoder, cross: false }, get)
  const ffn = ffnGraph({ id: 'ffn', title: 'Feed-forward network', prefix: `${pre}linear`, N, L, E, F: s.F, activation: s.activation }, get)
  const blocks: { node: InternalNode; extraIn?: string }[] = [
    { node: sub('sa', s.decoder ? 'masked self-attention' : 'self-attention', sa, (s.decoder ? `Each of the ${L} positions gathers information from itself and the previous ones. The mask hides the future. ${s.h} heads work in parallel.` : `Each of the ${L} positions gathers information from all the others. ${s.h} heads work in parallel, each on its own part of the features.`)) },
  ]
  if (cross) {
    const ca = attentionGraph({ id: 'cross_attn', title: 'Cross-attention', prefix: `${pre}multihead_attn.`, N, L, S, E, h: s.h, masked: false, cross: true }, get)
    blocks.push({ node: sub('ca', 'cross-attention', ca, 'The decoder looks at the source sentence. Its positions send the queries; the encoder output (memory) provides the keys and values.'), extraIn: 'mem' })
  }
  blocks.push({ node: sub('ffn', 'feed-forward', ffn, `A two-layer network that processes each position separately: it widens the vector to F = ${s.F} features, then returns to E.`) })

  const nodes: InternalNode[] = [node('x', 'x', 'input', [[N, L, E]], [], 'x \\in \\mathbb{R}^{N \\times L \\times E}', 'One vector of size E per position. It comes from the previous layer.')]
  if (cross) nodes.push(node('mem', 'memory', 'input', [[N, S, E]], [], 'm \\in \\mathbb{R}^{N \\times S \\times E}',
    s.S === undefined ? 'The output of an encoder, which this layer needs as a second input. The app cannot receive it here, so it assumes the same length as the target (S = L).' : `The output of the encoder: one vector for each of the ${S} source positions. Every decoder layer reads this same memory.`))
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
  nodes.push(node('y', 'output', 'output', [[N, L, E]], [], 'y \\in \\mathbb{R}^{N \\times L \\times E}', s.numLayers > 1 ? 'The same shape as the input, so it can feed the next layer. The result of the last layer leaves the stack.' : 'The same shape as the input, with information exchanged between positions.'))
  edges.push({ from: cur, to: 'y' })

  const kind = s.decoder ? 'Decoder' : 'Encoder'
  return {
    id: 'layer',
    title: `Transformer${kind}Layer`,
    subtitle: `${s.decoder ? 'One decoder layer: positions read what is already written, then the source if there is one, then each is processed on its own.' : 'One encoder layer: positions first exchange information (attention), then each is processed on its own (feed-forward).'} ${s.normFirst ? 'LayerNorm comes before each block (norm_first = True), which makes deep stacks easier to train.' : 'LayerNorm comes after each sum (norm_first = False), as in the original paper.'}`,
    nodes,
    edges,
    repeat: s.numLayers,
    repeatLabel: s.numLayers > 1 ? `× ${s.numLayers} layers (same structure, own weights)` : undefined,
    facts: [
      { label: 'Shape in and out', tex: `(N, L, E) = (${n(N)}, ${n(L)}, ${n(E)})`, note: 'Each layer returns the shape it receives, so any number of layers can be stacked.' },
      { label: 'Head size', tex: `d_k = E / h = ${n(E)} / ${s.h} = ${n(E / s.h)}`, note: 'Each head works on d_k of the E features.' },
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
        subtitle: 'The encoder reads the source sentence once and turns it into a memory. The decoder writes the target sentence, and each of its layers looks back at that memory. Open either stack to see one of its layers.',
        nodes: [
          node('src', 'source (embedded)', 'input', [src], [], 'src \\in \\mathbb{R}^{N \\times S \\times E}', 'The source tokens as vectors, usually with a positional encoding already added. They come from the previous layer.'),
          node('encoder', `Encoder × ${t.encoderLayers}`, 'block', [src], [], 'x_{l+1} = \\operatorname{EncoderLayer}_l(x_l)', `Each of the ${S} source positions gathers information from all the others, then is processed on its own${copies(t.encoderLayers)}.`, { detail: enc }),
          layerNorm('encoder_norm', 'LayerNorm (encoder)', src, 'encoder.norm', get),
          node('memory', 'memory', 'output', [src], [], 'm \\in \\mathbb{R}^{N \\times S \\times E}', 'The final output of the encoder. Every decoder layer consults it through cross-attention, where it provides the keys and values.'),
          node('tgt', 'target (embedded)', 'input', [tgt], [], 'tgt \\in \\mathbb{R}^{N \\times T \\times E}', 'The target tokens written so far, as vectors. They are shifted by one position, so each position must predict the next word. Their embedding table is not part of nn.Transformer and is not counted here.'),
          node('decoder', `Decoder × ${t.decoderLayers}`, 'block', [tgt], [], 'y_{l+1} = \\operatorname{DecoderLayer}_l(y_l, m)', `Each of the ${T} target positions reads the words before it, then consults the encoder memory, then is processed on its own${copies(t.decoderLayers)}.`, { detail: dec }),
          layerNorm('decoder_norm', 'LayerNorm (decoder)', tgt, 'decoder.norm', get),
          node('y', 'output', 'output', [tgt], [], 'y \\in \\mathbb{R}^{N \\times T \\times E}', 'One vector per target position. A Linear layer placed after this one turns it into a score for each word of the vocabulary.'),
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
          { label: 'Source length', tex: `S = ${n(S)}`, note: 'Number of tokens read by the encoder.' },
          { label: 'Target length', tex: `T = ${n(T)}`, note: 'Number of tokens handled by the decoder, so also the length of the output.' },
          { label: 'Head size', tex: `d_k = E / h = ${n(E)} / ${t.h} = ${n(E / t.h)}`, note: 'Each head works on d_k of the E features.' },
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
        title: 'Embedding lookup', subtitle: 'A network computes with vectors, but text arrives as integers (token ids). This layer stores one learned vector per token of the vocabulary and replaces each id by its vector. During training, tokens used in similar ways get similar vectors.',
        nodes: [
          node('ids', 'token ids', 'input', [[N, L]], [], `\\text{ids} \\in \\{0, \\dots, ${n(V - 1)}\\}^{N \\times L}`, 'The text as integers, one per position. The value of an id has no meaning: token 12 is not "larger" than token 5.'),
          node('lookup', 'table[ids]', 'lookup', [[N, L, E]], [whole(table)], `y_{n,t} = W[\\text{ids}_{n,t}],\\ W \\in \\mathbb{R}^{${n(V)} \\times ${n(E)}}`, 'Each id selects its row in the table. It is a simple read, without any multiplication.'),
          node('y', 'vectors', 'output', [[N, L, E]], [], `y \\in \\mathbb{R}^{N \\times L \\times ${n(E)}}`, 'Each id has become a vector, which adds a last dimension of size E.'),
        ],
        edges: [{ from: 'ids', to: 'lookup' }, { from: 'lookup', to: 'y' }],
        repeat: 1,
        facts: [{ label: 'Size of the table', tex: `V \\times E = ${n(V)} \\times ${n(E)} = ${n(V * E)}`, note: 'One row of E numbers for each of the V tokens. The length of the text does not matter.' }],
      },
    ],
  }
}
