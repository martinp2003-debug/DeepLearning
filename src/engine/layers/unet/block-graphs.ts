import type { Shape, InternalGraph, InternalEdge, InternalNode } from '../../types'
import { node, chain } from '../../internals'
import { Builder } from './builder'
import { n, product } from '../../tex'

export const input = (id: string, label: string, shape: Shape, note?: string) => node(id, label, 'input', [shape], [], undefined, note)

export const timeInput = (b: Builder) => input('t', 'time embedding', [b.cfg.N, b.cfg.time], 'A vector that tells the block how noisy the image is. The same weights handle every noise level, so they need this information to know how much to remove.')

export const textInput = (b: Builder) => input('text', 'text tokens', b.text, 'The prompt as a list of vectors, one per token, computed by a separate text encoder.')

export const blockNode = (id: string, label: string, shape: Shape, note: string, detail: InternalGraph) => node(id, label, 'block', [shape], [], undefined, note, { detail })

const GN = '\\operatorname{GroupNorm}(x)'

export const SILU = 'x\\,\\sigma(x)'

export const SILU_NOTE = 'A smooth version of ReLU: large positive values pass, negative values are mostly removed. Without a non-linearity, two convolutions in a row would be equivalent to a single one.'

export function resnet(b: Builder, name: string, level: number, cin: number, c: number): InternalGraph {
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

export function transformer(b: Builder, name: string, level: number, c: number): InternalGraph {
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
