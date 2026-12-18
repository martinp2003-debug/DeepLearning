import { type UNetConfig, latent } from './config'
import type { InternalNode, Shape, InternalEdge, InternalGraph } from '../../types'
import { node, chain } from '../../internals'
import { Builder, type Part } from './builder'
import { input, timeInput, textInput, blockNode, resnet, transformer, SILU, SILU_NOTE } from './block-graphs'
import { n } from '../../tex'

export function inputs(cfg: UNetConfig): InternalNode[] {
  const x = node('x', 'x_t (noisy latent)', 'input', [latent(cfg)], [], 'x_t = \\sqrt{\\bar\\alpha_t}\\, x_0 + \\sqrt{1 - \\bar\\alpha_t}\\, \\varepsilon', 'The image to clean: a clean image x_0 mixed with random noise ε. In Stable Diffusion it is not made of pixels but is a latent, an image compressed by a separate network.')
  return cfg.context ? [x, node('text', 'text tokens', 'input', [[cfg.N, cfg.contextLength, cfg.context]], [], 'c \\in \\mathbb{R}^{N \\times S \\times d_c}', 'The prompt, as one vector of size d_c per token. A separate text encoder produces it, so its parameters are not counted in this layer.')] : [x]
}

/** A tensor kept by the down path for the up path. */
export interface Skip {
  /** Top-level node that produced it. */
  from: string
  shape: Shape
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
