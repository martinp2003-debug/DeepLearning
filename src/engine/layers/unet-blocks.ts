/**
 * Building blocks of the diffusion U-Net. Each builder creates the parameters of a block and, at the
 * same time, the graph node that owns them, so the inside view and the counts cannot disagree.
 *
 * Structure and parameter names follow diffusers (ResnetBlock2D, Transformer2DModel, CrossAttnDownBlock2D,
 * CrossAttnUpBlock2D, UNetMidBlock2DCrossAttn), configured as in Stable Diffusion v1.5:
 *   resnet       GN(C_in) conv3×3 | time Linear(T → C) | GN(C) conv3×3 | 1×1 shortcut if C_in ≠ C
 *   transformer  GN, 1×1 in | LN self-attn | LN cross-attn | LN GEGLU feed-forward (×4) | 1×1 out
 *                attention projections q, k, v have no bias, the output projection has one
 */
import { group, n, product } from '../tex'
import { chain, node, whole } from '../internals'
import type { InternalEdge, InternalGraph, InternalNode, InternalParam, ParamGroup, ParamGroupKind, Shape } from '../types'

export interface UNetConfig {
  N: number
  C: number
  H: number
  W: number
  /** Channels of each resolution level. */
  channels: number[]
  layers: number
  /** Level i has transformer blocks. */
  attention: boolean[]
  /** Size of a text token; 0 = no text conditioning, hence no cross-attention. */
  context: number
  contextLength: number
  heads: number
  groups: number
  /** Size T of the time embedding. */
  time: number
}

/** A tensor kept by the down path for the up path. */
export interface Skip {
  /** Top-level node that produced it. */
  from: string
  shape: Shape
}

export interface Part {
  nodes: InternalNode[]
  edges: InternalEdge[]
}

/** Collects the parameters of one network (`prefix`), all trainable or all frozen. */
export class Builder {
  readonly params: ParamGroup[] = []
  constructor(
    readonly cfg: UNetConfig,
    readonly prefix = '',
    readonly trainable = true,
  ) {}

  add(name: string, kind: ParamGroupKind, shape: number[]): InternalParam {
    const g = group(this.prefix + name, kind, shape, this.trainable)
    this.params.push(g)
    return whole(g)
  }
  /** Weight and optional bias of a Linear (k = 0), a convolution, or a norm (inp = 0). */
  op(name: string, out: number, inp: number, k = 0, bias = true): InternalParam[] {
    const shape = inp === 0 ? [out] : k ? [out, inp, k, k] : [out, inp]
    const w = this.add(`${name}.weight`, 'weight', shape)
    return bias ? [w, this.add(`${name}.bias`, 'bias', [out])] : [w]
  }
  count(prefix: string): number {
    return this.params.filter((g) => g.name.startsWith(this.prefix + prefix)).reduce((a, g) => a + g.count, 0)
  }

  get text(): Shape {
    return [this.cfg.N, this.cfg.contextLength, this.cfg.context]
  }
  /** Feature map of level i with c channels. */
  map(level: number, c: number): Shape {
    return [this.cfg.N, c, this.cfg.H / 2 ** level, this.cfg.W / 2 ** level]
  }
}

const input = (id: string, label: string, shape: Shape, note?: string) => node(id, label, 'input', [shape], [], undefined, note)
const timeInput = (b: Builder) => input('t', 'time embedding', [b.cfg.N, b.cfg.time], 'A vector that tells the block how noisy the image is. The same weights handle every noise level, so they need this information to know how much to remove.')
const textInput = (b: Builder) => input('text', 'text tokens', b.text, 'The prompt as a list of vectors, one per token, computed by a separate text encoder.')
const blockNode = (id: string, label: string, shape: Shape, note: string, detail: InternalGraph) => node(id, label, 'block', [shape], [], undefined, note, { detail })

const GN = '\\operatorname{GroupNorm}(x)'
const SILU = 'x\\,\\sigma(x)'
const SILU_NOTE = 'A smooth version of ReLU: large positive values pass, negative values are mostly removed. Without a non-linearity, two convolutions in a row would be equivalent to a single one.'

function resnet(b: Builder, name: string, level: number, cin: number, c: number): InternalGraph {
  const [x, y] = [b.map(level, cin), b.map(level, c)]
  const t = [b.cfg.N, c]
  const nodes = [
    input('x', 'x', x),
    node('norm1', 'GroupNorm', 'norm', [x], b.op(`${name}.norm1`, cin, 0), GN, `Rescales each of the ${b.cfg.groups} groups of channels to mean 0 and variance 1. It never looks at the other images of the batch, so it works even with a batch of 1.`),
    node('act1', 'SiLU', 'activation', [x], [], SILU, SILU_NOTE),
    node('conv1', 'conv 3×3', 'linear', [y], b.op(`${name}.conv1`, c, cin, 3), `C_{in} = ${n(cin)} \\to C = ${n(c)}`, 'Mixes each position with its 8 neighbours and all channels, and sets the number of output channels.'),
    timeInput(b),
    node('tproj', 'SiLU, Linear (T → C)', 'linear', [t], b.op(`${name}.time_emb_proj`, c, b.cfg.time), 'W_t\\,\\mathrm{SiLU}(t) + b_t', 'Turns the time vector into one number per channel, so that each noise level can strengthen or weaken different features.'),
    node('addt', '+ time', 'elementwise', [y], [], 'h + t_{:,:,1,1}', 'The number of each channel is added at every position of that channel: the noise level is a property of the whole image, not of one place.'),
    node('norm2', 'GroupNorm', 'norm', [y], b.op(`${name}.norm2`, c, 0), GN, 'Rescales the features again after the time vector was added, so the next convolution receives values of a steady size.'),
    node('act2', 'SiLU', 'activation', [y], [], SILU, SILU_NOTE),
    node('conv2', 'conv 3×3', 'linear', [y], b.op(`${name}.conv2`, c, c, 3), `C \\to C = ${n(c)}`, 'A second 3×3 convolution. It now sees features that already depend on the noise level.'),
  ]
  const edges = [...chain('x', 'norm1', 'act1', 'conv1', 'addt', 'norm2', 'act2', 'conv2', 'add', 'y'), ...chain('t', 'tproj', 'addt')]
  if (cin !== c) {
    nodes.push(node('short', 'conv 1×1 (shortcut)', 'linear', [y], b.op(`${name}.conv_shortcut`, c, cin, 1), `C_{in} = ${n(cin)} \\to C = ${n(c)}`, 'The shortcut is added to the result, and a sum needs the same number of channels on both sides. A 1×1 convolution changes the channels without mixing neighbours.'))
    edges.push({ from: 'x', to: 'short', kind: 'residual' }, { from: 'short', to: 'add', kind: 'residual' })
  } else edges.push({ from: 'x', to: 'add', kind: 'residual' })
  nodes.push(node('add', '+ residual', 'residual', [y], [], 'x + f(x, t)', 'Adds the input of the block to its result. The convolutions only have to learn a correction, and gradients flow straight through the sum.'), node('y', 'output', 'output', [y], [], undefined, 'Same height and width as the input. A following block may read it and also save it as a skip.'))
  return { id: 'resnet', title: `ResNet block (${cin} → ${c} channels)`, subtitle: 'Two 3×3 convolutions compute a correction that is added to the input. Between them, the block adds the time vector, which is how the noise level reaches every layer of the U-Net.', nodes, edges, repeat: 1 }
}

function attention(b: Builder, name: string, tokens: number, c: number, cross: boolean): InternalGraph {
  const { N, heads: h, context, contextLength } = b.cfg
  const S = cross ? contextLength : tokens
  const kv = cross ? context : c
  const dk = c / h
  const src = cross ? 'text' : 'x'
  const from = cross ? 'y' : 'x'
  const scores = [N, h, tokens, S]
  return {
    id: cross ? 'cross_attn' : 'self_attn',
    title: cross ? 'Cross-attention to the text' : 'Self-attention between positions',
    subtitle: cross ? `This is where the prompt guides the image. Each of the ${tokens} image positions sends a query, compares it with the keys of the ${S} text tokens, and receives a mix of the values of the tokens that match.` : `Each of the ${tokens} positions compares itself with all the others and gathers information from those that matter, however far away they are. A convolution only sees close neighbours.`,
    nodes: [
      input('x', cross ? 'x (image tokens)' : 'x', [N, tokens, c]),
      ...(cross ? [textInput(b)] : []),
      node('q', 'Q, split in heads', 'linear', [[N, h, tokens, dk]], b.op(`${name}.to_q`, c, c, 0, false), 'Q = x W_Q^\\top', cross ? 'The query: what this image position is looking for in the prompt.' : 'The query: what this position is looking for in the others.', { heads: h }),
      node('k', 'K, split in heads', 'linear', [[N, h, S, dk]], b.op(`${name}.to_k`, c, kv, 0, false), `K = ${from} W_K^\\top,\\ W_K \\in \\mathbb{R}^{${n(c)} \\times ${n(kv)}}`, cross ? 'The key: a description of each text token, to be compared with the queries.' : 'The key: a description of each position, to be compared with the queries.', { heads: h }),
      node('v', 'V, split in heads', 'linear', [[N, h, S, dk]], b.op(`${name}.to_v`, c, kv, 0, false), `V = ${from} W_V^\\top`, 'The value: the content that is passed on when a query matches the key.', { heads: h }),
      node('scores', 'Q·Kᵀ / √d_k', 'matmul', [scores], [], '\\frac{Q K^\\top}{\\sqrt{d_k}}', cross ? 'One score for each pair (image position, text token): a high score means that the token matters at this place. Dividing by √d_k keeps the scores in a range where softmax can still learn.' : `One score for each pair of positions, so ${tokens} × ${tokens} per head. Doubling H and W gives 16 times more scores, which is why attention becomes expensive at high resolution.`, { heads: h }),
      node('softmax', 'softmax (over keys)', 'softmax', [scores], [], '\\operatorname{softmax}_j(\\cdot)', 'Turns the scores of each query into positive weights that sum to 1.', { heads: h }),
      node('av', 'A·V', 'matmul', [[N, h, tokens, dk]], [], 'A V', 'Each position receives the average of the values, weighted by its own attention weights.', { heads: h }),
      node('out', 'concat, out projection', 'linear', [[N, tokens, c]], b.op(`${name}.to_out.0`, c, c), '\\operatorname{concat}(\\cdot)\\, W_O^\\top + b_O', 'Puts the heads side by side again, then mixes what they found with one learned matrix.'),
      node('y', 'output', 'output', [[N, tokens, c]]),
    ],
    edges: [{ from: 'x', to: 'q' }, { from: src, to: 'k' }, { from: src, to: 'v' }, ...chain('q', 'scores', 'softmax', 'av', 'out', 'y'), { from: 'k', to: 'scores' }, { from: 'v', to: 'av' }],
    repeat: 1,
    facts: [{ label: 'Head size', tex: `d_k = C / h = ${n(c)} / ${h} = ${n(dk)}` }],
    attention: { heads: h, dk, embed: c, queryLength: tokens, keyLength: S, scoreShape: scores, scoreElements: product(scores), masked: false, cross },
  }
}

function transformer(b: Builder, name: string, level: number, c: number): InternalGraph {
  const x = b.map(level, c)
  const tokens = x[2] * x[3]
  const s = [b.cfg.N, tokens, c]
  const tb = `${name}.transformer_blocks.0`
  const nodes = [
    input('x', 'x', x),
    node('norm', 'GroupNorm', 'norm', [x], b.op(`${name}.norm`, c, 0), GN, 'Rescales groups of channels to mean 0 and variance 1, so attention receives values of a steady size.'),
    node('in', 'conv 1×1, flatten', 'linear', [s], b.op(`${name}.proj_in`, c, c, 1), '(N, C, H, W) \\to (N, HW, C)', `Attention works on a list of vectors, so the ${x[2]} × ${x[3]} grid is unrolled: each position becomes one token with C features.`),
  ]
  const edges: InternalEdge[] = [...chain('x', 'norm', 'in')]
  let last = 'in'
  /** Pre-norm residual sub-layer: last + f(LayerNorm(last)). */
  const sub = (i: number, f: () => InternalNode) => {
    const ln = node(`norm${i}`, 'LayerNorm', 'norm', [s], b.op(`${tb}.norm${i}`, c, 0), '\\operatorname{LayerNorm}(x)', 'Rescales each token on its own to mean 0 and variance 1, which keeps training stable.')
    const inner = f()
    const add = node(`add${i}`, '+ residual', 'residual', [s], [], 'x + f(x)', 'Adds the input of the sub-layer to its result, so the sub-layer only learns a correction.')
    nodes.push(ln, inner, add)
    edges.push(...chain(last, ln.id, inner.id, add.id), { from: last, to: add.id, kind: 'residual' })
    last = add.id
  }
  sub(1, () => blockNode('attn1', 'self-attention', s, 'Every position looks at all the others. This keeps distant parts consistent, for example two eyes of the same colour.', attention(b, `${tb}.attn1`, tokens, c, false)))
  if (b.cfg.context) {
    nodes.push(textInput(b))
    sub(2, () => blockNode('attn2', 'cross-attention', s, 'Every image position looks at the tokens of the prompt and takes in those that concern it. Without this block, the text would have no effect.', attention(b, `${tb}.attn2`, tokens, c, true)))
    edges.push({ from: 'text', to: 'attn2' })
  }
  sub(3, () => blockNode('ff', 'GEGLU feed-forward', s, 'A small two-layer network applied to each token separately. Attention gathers information; this block processes it.', {
    id: 'ff',
    title: 'GEGLU feed-forward', subtitle: 'GEGLU computes two versions of each token: one carries the content, the other decides how much of it passes. This gate replaces the plain activation of a standard feed-forward block.',
    nodes: [
      input('x', 'x', s),
      node('proj', 'Linear (C → 2·4C)', 'linear', [[...s.slice(0, 2), 8 * c]], b.op(`${tb}.ff.net.0.proj`, 8 * c, c), 'x W^\\top + b', 'Produces 8·C features at once: 4·C for the content a and 4·C for the gate g.'),
      node('split', 'split in two', 'split', [[...s.slice(0, 2), 4 * c], [...s.slice(0, 2), 4 * c]], [], '[a, g]', 'Cuts the features into two halves: the content a and the gate g.'),
      node('gate', 'a ⊙ GELU(g)', 'elementwise', [[...s.slice(0, 2), 4 * c]], [], 'a \\odot \\operatorname{GELU}(g)', 'Multiplies the two halves feature by feature. Where GELU(g) is close to 0, the content a is blocked.'),
      node('out', 'Linear (4C → C)', 'linear', [s], b.op(`${tb}.ff.net.2`, c, 4 * c), 'x W^\\top + b', 'Projects from 4·C back to C features, so the result can be added to the input.'),
      node('y', 'output', 'output', [s]),
    ],
    edges: [...chain('x', 'proj', 'split', 'gate', 'out', 'y')],
    repeat: 1,
  }))
  nodes.push(
    node('out', 'unflatten, conv 1×1', 'linear', [x], b.op(`${name}.proj_out`, c, c, 1), '(N, HW, C) \\to (N, C, H, W)', 'Puts the tokens back at their place in the grid, then mixes the channels with a 1×1 convolution.'),
    node('add', '+ residual', 'residual', [x], [], 'x + f(x)', 'Adds the original feature map. If attention finds nothing useful, the image passes unchanged.'),
    node('y', 'output', 'output', [x]),
  )
  edges.push(...chain(last, 'out', 'add', 'y'), { from: 'x', to: 'add', kind: 'residual' })
  return { id: 'transformer', title: 'Spatial transformer', subtitle: b.cfg.context ? 'The feature map is read as a list of positions. They first look at each other (self-attention), then at the prompt (cross-attention), then each one is processed on its own (feed-forward).' : 'The feature map is read as a list of positions. They first look at each other (self-attention), then each one is processed on its own (feed-forward).', nodes, edges, repeat: 1 }
}

/** Resnets (each followed by a transformer when `attn`), shared by the down, mid and up blocks. */
class Level {
  nodes: InternalNode[]
  edges: InternalEdge[] = []
  last = 'x'
  constructor(
    readonly b: Builder,
    readonly name: string,
    readonly level: number,
    readonly c: number,
    readonly attn: boolean,
    x: Shape,
  ) {
    this.nodes = [input('x', 'x', x), timeInput(b), ...(attn && b.cfg.context ? [textInput(b)] : [])]
  }
  push(x: InternalNode, ...also: string[]) {
    this.nodes.push(x)
    this.edges.push({ from: this.last, to: x.id }, ...also.map((from) => ({ from, to: x.id })))
    this.last = x.id
  }
  res(i: number, cin: number) {
    this.push(blockNode(`res${i}`, `ResNet block ${i + 1}`, this.b.map(this.level, this.c), 'Two 3×3 convolutions that refine the features and take the noise level into account. Open it to see where the time vector is added.', resnet(this.b, `${this.name}.resnets.${i}`, this.level, cin, this.c)), 't')
  }
  att(i: number) {
    const also = this.b.cfg.context ? ['text'] : []
    this.push(blockNode(`attn${i}`, `transformer ${i + 1}`, this.b.map(this.level, this.c), (this.b.cfg.context ? 'Lets every position look at all the others, then at the prompt. The ResNet block before it only sees a small neighbourhood.' : 'Lets every position look at all the others. The ResNet block before it only sees a small neighbourhood.'), transformer(this.b, `${this.name}.attentions.${i}`, this.level, this.c)), ...also)
  }
  graph(id: string, title: string, subtitle: string, y: Shape): InternalGraph {
    this.push(node('y', 'output', 'output', [y]))
    return { id, title, subtitle, nodes: this.nodes, edges: this.edges, repeat: 1 }
  }
}

const sideEdges = (b: Builder, id: string, attn: boolean): InternalEdge[] => [
  { from: 'time', to: id },
  ...(attn && b.cfg.context ? [{ from: 'text', to: id }] : []),
]

export interface Encoder extends Part {
  skips: Skip[]
}

/** Timestep → sinusoids → MLP. Node `time` is the embedding T read by every block. */
export function timeEmbedding(b: Builder): Part {
  const { N, channels, time } = b.cfg
  const s = [N, time]
  return {
    nodes: [
      node('t', 't (timestep)', 'input', [[N]], [], 't \\in \\{0, \\dots, 999\\}^N', 'The step of the diffusion process, one integer per image: 0 is almost clean, 999 is pure noise.'),
      node('time', 'time embedding', 'block', [s], [], undefined, 'Turns the step number t into a vector of size T. Every ResNet block reads this same vector to know how much noise to expect.', {
        detail: {
          id: 'time',
          title: 'Time embedding', subtitle: 'A single number such as 300 is a poor input for a network. It is first spread over many sine and cosine waves, then a small two-layer network turns these waves into the vector that all blocks read.',
          nodes: [
            input('t', 't', [N]),
            node('sin', 'sinusoids', 'elementwise', [[N, channels[0]]], [], '[\\sin(t\\,\\omega_i), \\cos(t\\,\\omega_i)]', 'Evaluates sines and cosines of many frequencies at t, as positional encoding does. Close steps get similar vectors, distant steps very different ones.'),
            node('l1', 'Linear', 'linear', [s], b.op('time_embedding.linear_1', time, channels[0]), 'x W_1^\\top + b_1', 'Mixes the waves into T learned features.'),
            node('act', 'SiLU', 'activation', [s], [], SILU, SILU_NOTE),
            node('l2', 'Linear', 'linear', [s], b.op('time_embedding.linear_2', time, time), 'x W_2^\\top + b_2', 'Produces the final time vector of size T.'),
            node('y', 'output', 'output', [s]),
          ],
          edges: chain('t', 'sin', 'l1', 'act', 'l2', 'y'),
          repeat: 1,
        },
      }),
    ],
    edges: chain('t', 'time'),
  }
}

/** conv_in and the down path: everything before the mid block. */
export function downPath(b: Builder): Encoder {
  const { C, channels, layers, attention: attn } = b.cfg
  const nodes = [node('conv_in', 'conv 3×3 (in)', 'linear', [b.map(0, channels[0])], b.op('conv_in', channels[0], C, 3), `C = ${n(C)} \\to ${n(channels[0])}`, `Turns the ${C} input channels into ${channels[0]} feature maps at the same resolution. Its output is also saved as the first skip.`)]
  const edges: InternalEdge[] = []
  const skips: Skip[] = [{ from: 'conv_in', shape: b.map(0, channels[0]) }]
  channels.forEach((c, i) => {
    const id = `down${i}`
    const cin = channels[Math.max(0, i - 1)]
    const lv = new Level(b, `down_blocks.${i}`, i, c, attn[i], b.map(i, cin))
    const shape = b.map(i, c)
    const keep = (from: string, s: Shape) => {
      const k = `skip${skips.length}`
      lv.nodes.push(node(k, 'skip (kept)', 'output', [s], [], undefined, 'A copy of these features is kept. The up path reads it at the same resolution, to recover details that the smaller maps have lost.'))
      lv.edges.push({ from, to: k, kind: 'residual' })
      skips.push({ from: id, shape: s })
    }
    for (let j = 0; j < layers; j++) {
      lv.res(j, j === 0 ? cin : c)
      if (attn[i]) lv.att(j)
      keep(lv.last, shape)
    }
    const down = i < channels.length - 1
    const out = down ? b.map(i + 1, c) : shape
    if (down) {
      lv.push(node('down', 'conv 3×3, stride 2', 'linear', [out], b.op(`down_blocks.${i}.downsamplers.0.conv`, c, c, 3), 'H \\to H/2,\\ W \\to W/2', 'Halves H and W by moving the 3×3 filter two pixels at a time. Unlike max pooling, the network learns what to keep.'))
      keep('down', out)
    }
    nodes.push(blockNode(id, `down ${i + 1}: ${c} channels`, out, `${layers} ResNet block${layers > 1 ? 's' : ''}${attn[i] ? ', each followed by attention,' : ''} refine the features at this resolution${down ? ', then a convolution halves H and W' : ''}. Each result is also saved as a skip for the up path.`, lv.graph(id, `Down block ${i + 1}`, `This level works with ${c} channels at ${shape[2]} × ${shape[3]}. The nodes named skip are copies sent across to the up path.`, out)))
    edges.push({ from: i ? `down${i - 1}` : 'conv_in', to: id }, ...sideEdges(b, id, attn[i]))
  })
  return { nodes, edges, skips }
}

export function midBlock(b: Builder): Part {
  const level = b.cfg.channels.length - 1
  const c = b.cfg.channels[level]
  const shape = b.map(level, c)
  const lv = new Level(b, 'mid_block', level, c, true, shape)
  lv.res(0, c)
  lv.att(0)
  lv.res(1, c)
  return {
    nodes: [blockNode('mid', `mid: ${c} channels`, shape, 'A ResNet block, a transformer and a second ResNet block at the lowest resolution. Each position now covers a large part of the image, so this is where the overall composition is decided.', lv.graph('mid', 'Mid block', `The bottom of the U: ${c} channels at ${shape[2]} × ${shape[3]}. The map is small enough for every position to look at all the others cheaply.`, shape))],
    edges: [{ from: `down${level}`, to: 'mid' }, ...sideEdges(b, 'mid', true)],
  }
}

/** Up path and output convolution. Each resnet concatenates one skip, taken from the last to the first. */
export function upPath(b: Builder, skips: Skip[]): Part {
  const { C, channels, layers, attention: attn } = b.cfg
  const stack = [...skips]
  const nodes: InternalNode[] = []
  const edges: InternalEdge[] = []
  let prev = channels[channels.length - 1]
  for (let j = 0; j < channels.length; j++) {
    const i = channels.length - 1 - j
    const id = `up${j}`
    const c = channels[i]
    const lv = new Level(b, `up_blocks.${j}`, i, c, attn[i], b.map(i, prev))
    const used = new Map<string, number>()
    for (let r = 0; r <= layers; r++) {
      const s = stack.pop()!
      used.set(s.from, (used.get(s.from) ?? 0) + 1)
      const source = s.from === 'conv_in' ? 'the input convolution' : `down block ${Number(s.from.slice(4)) + 1}`
      lv.nodes.push(input(`skip${r}`, `skip ${r + 1}`, s.shape, `Features saved by ${source} at this same resolution. They still contain fine details such as edges.`))
      lv.push(node(`cat${r}`, 'concat channels', 'concat', [b.map(i, prev + s.shape[1])], [], `${n(prev)} + ${n(s.shape[1])} = ${n(prev + s.shape[1])}`, 'Places the channels of the skip next to the current ones: the current features say what is in the image, the skip says exactly where. The next ResNet block merges the two.'))
      lv.edges.push({ from: `skip${r}`, to: `cat${r}`, kind: 'residual' })
      lv.res(r, prev + s.shape[1])
      if (attn[i]) lv.att(r)
      prev = c
    }
    const up = i > 0
    const out = up ? b.map(i - 1, c) : b.map(i, c)
    if (up) {
      lv.push(node('upsample', 'nearest ×2', 'elementwise', [out], [], 'y_{i,j} = x_{\\lfloor i/2 \\rfloor, \\lfloor j/2 \\rfloor}', 'Doubles H and W by copying each value into a 2 × 2 square. No parameters and no new detail yet.'))
      lv.push(node('conv', 'conv 3×3', 'linear', [out], b.op(`up_blocks.${j}.upsamplers.0.conv`, c, c, 3), 'C \\to C', 'A learned 3×3 convolution that smooths the copied squares. The next blocks then add the detail.'))
    }
    const at = b.map(i, c)
    nodes.push(blockNode(id, `up ${j + 1}: ${c} channels`, out, `${layers + 1} ResNet blocks${attn[i] ? ', each followed by attention,' : ''} rebuild the detail at this resolution. Each one first reads a skip from the down path${up ? ', and the result is then doubled in height and width' : ''}.`, lv.graph(id, `Up block ${j + 1}`, `This level works with ${c} channels at ${at[2]} × ${at[3]}. Each ResNet block starts by joining one skip to the current features.`, out)))
    edges.push({ from: j ? `up${j - 1}` : 'mid', to: id }, ...sideEdges(b, id, attn[i]))
    for (const [from, count] of used) edges.push({ from, to: id, kind: 'residual', label: count > 1 ? `${count} skips` : 'skip', skipCount: count })
  }
  const y = b.map(0, channels[0])
  nodes.push(
    node('norm_out', 'GroupNorm, SiLU', 'norm', [y], b.op('conv_norm_out', channels[0], 0), '\\mathrm{SiLU}(\\operatorname{GroupNorm}(x))', 'A last normalization and activation, which bring the features to a steady scale before the output convolution.'),
    node('conv_out', 'conv 3×3 (out)', 'linear', [b.map(0, C)], b.op('conv_out', C, channels[0], 3), `${n(channels[0])} \\to C = ${n(C)}`, `Compresses the ${channels[0]} feature maps into the ${C} channels of the predicted noise.`),
  )
  edges.push(...chain(`up${channels.length - 1}`, 'norm_out', 'conv_out'))
  return { nodes, edges }
}
