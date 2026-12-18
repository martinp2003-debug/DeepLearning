/**
 * UNet2D and ControlNet: composite layers, because skip connections cannot be written as a chain.
 *
 * UNet2D follows diffusers UNet2DConditionModel. The defaults are Stable Diffusion v1.5:
 * 859 520 964 parameters, the published total. ControlNet adds the trainable copy of
 * diffusers ControlNetModel: 361 279 120 trainable parameters next to the locked U-Net.
 * Checked against hand-written torch modules: scripts/torch_generative.py.
 * Simplification: cross_attention_dim = 0 removes the cross-attention sub-layer; the older attention
 * block of the unconditional diffusers UNet2DModel (no feed-forward) is not modelled.
 */
import { expand, n, rankMismatch, shapeTex } from '../tex'
import { chain, node } from '../internals'
import { denoisingSection } from './dit'
import { Builder, downPath, midBlock, timeEmbedding, upPath, type Encoder, type Part, type Skip, type UNetConfig } from './unet-blocks'
import { DimensionError, type ComputeResult, type ExplainSection, type ExplainStep, type InternalGraph, type InternalNode, type LayerDef, type ParamDef, type ParamValue, type Shape } from '../types'

const unetParams: ParamDef[] = [
  { key: 'block_out_channels', label: 'block_out_channels', kind: 'ints', default: [320, 640, 1280, 1280], min: 1, help: 'Channels of each resolution level, such as 320,640,1280,1280. Each level after the first halves H and W.' },
  { key: 'layers_per_block', label: 'layers_per_block', kind: 'int', default: 2, min: 1, help: 'ResNet blocks per level on the way down. The way up has one more, to read every skip.' },
  { key: 'attention_levels', label: 'attention_levels', kind: 'ints', default: [1, 1, 1, 0], min: 0, max: 1, help: 'One value per level: 1 adds a transformer after each ResNet block, 0 does not. The mid block always has one.' },
  { key: 'cross_attention_dim', label: 'cross_attention_dim', kind: 'int', default: 768, min: 0, help: 'Size of a text token (768 for the CLIP encoder of Stable Diffusion v1). 0 = no text conditioning.' },
  { key: 'context_length', label: 'context_length', kind: 'int', default: 77, min: 1, help: 'Number of text tokens. Changes the attention matrices, not the parameters.' },
  { key: 'num_heads', label: 'num_heads', kind: 'int', default: 8, min: 1 },
  { key: 'norm_num_groups', label: 'norm_num_groups', kind: 'int', default: 32, min: 1, help: 'Groups of every GroupNorm. Must divide all block_out_channels.' },
  { key: 'time_embedding_dim', label: 'time_embedding_dim', kind: 'int', default: 0, min: 0, help: 'Size T of the time embedding. 0 = 4 × the channels of the first level.' },
]

function readConfig(type: string, input: Shape, p: Record<string, ParamValue>): UNetConfig {
  if (input.length !== 4) throw new DimensionError(rankMismatch(type, '4', '(N, C, H, W)', input))
  const [N, C, H, W] = input
  const channels = Array.isArray(p.block_out_channels) ? p.block_out_channels : [p.block_out_channels as number]
  const heads = p.num_heads as number
  const groups = p.norm_num_groups as number
  const attention = expand(p.attention_levels, channels.length, 'attention_levels (one value per level of block_out_channels)').map(Boolean)
  const f = 2 ** (channels.length - 1)
  if (H % f || W % f) {
    throw new DimensionError(`H = ${H} and W = ${W} must be divisible by ${f}: ${channels.length} levels halve the resolution ${channels.length - 1} times, and each skip must meet a tensor of its own size on the way up.`)
  }
  if (channels[0] % 2) throw new DimensionError(`The first value of block_out_channels (${channels[0]}) must be even: it is also the number of sines and cosines that encode the timestep.`)
  channels.forEach((c, i) => {
    if (c % groups) throw new DimensionError(`norm_num_groups = ${groups} must divide every value of block_out_channels, but not ${c}. Change one of them.`)
    const attends = attention[i] || i === channels.length - 1
    if (attends && c % heads) throw new DimensionError(`num_heads = ${heads} must divide the channels of every level with attention, but not ${c}. Change one of them.`)
  })
  return { N, C, H, W, channels, layers: p.layers_per_block as number, attention, context: p.cross_attention_dim as number, contextLength: p.context_length as number, heads, groups, time: (p.time_embedding_dim as number) || 4 * channels[0] }
}

const latent = (cfg: UNetConfig): Shape => [cfg.N, cfg.C, cfg.H, cfg.W]

function inputs(cfg: UNetConfig): InternalNode[] {
  const x = node('x', 'x_t (noisy latent)', 'input', [latent(cfg)], [], 'x_t = \\sqrt{\\bar\\alpha_t}\\, x_0 + \\sqrt{1 - \\bar\\alpha_t}\\, \\varepsilon', 'Image, or compressed image (latent), with noise added.')
  return cfg.context ? [x, node('text', 'text tokens', 'input', [[cfg.N, cfg.contextLength, cfg.context]], [], 'c \\in \\mathbb{R}^{N \\times S \\times d_c}', 'The prompt, encoded by a separate text encoder that is not counted here.')] : [x]
}

const merge = (...parts: Part[]): Part => ({ nodes: parts.flatMap((p) => p.nodes), edges: parts.flatMap((p) => p.edges) })
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0)
const plus = (xs: number[]) => xs.map(n).join(' + ')

/** Dimensions of the levels and of the concatenations. */
function pathSteps(cfg: UNetConfig, skips: Skip[]): ExplainStep[] {
  const { channels, layers, H, W } = cfg
  const last = channels[channels.length - 1]
  const s = skips[skips.length - 1].shape[1]
  return [
    ...channels.map((c, i) => ({ label: `Level ${i + 1}${cfg.attention[i] ? ', with attention' : ''}`, formula: `(N, C_${i + 1}, H / 2^${i}, W / 2^${i})`, result: shapeTex([cfg.N, c, H / 2 ** i, W / 2 ** i]) })),
    { label: 'Skips: conv_in, every ResNet block, every downsampling', formula: '1 + L \\cdot n + (L - 1)', substitution: `1 + ${channels.length} \\cdot ${layers} + ${channels.length - 1}`, result: n(skips.length) },
    { label: 'Skip connection on the way up: channels are concatenated', formula: 'C_{in} = C_{prev} + C_{skip}', substitution: `${n(last)} + ${n(s)}`, result: n(last + s) },
  ]
}

function blockSteps(cfg: UNetConfig, b: Builder): ExplainStep[] {
  const { channels, context: X, time: T } = cfg
  const c = channels[0]
  const cl = channels[channels.length - 1]
  const cin = 2 * cl // mid block output + last skip
  const res = (a: number, o: number) => [2 * a, 9 * a * o + o, T * o + o, 2 * o, 9 * o * o + o, ...(a === o ? [] : [a * o + o])]
  const tr = [2 * c, 2 * (c * c + c), 2 * c + 4 * c * c + c, ...(X ? [2 * c + 2 * c * c + 2 * X * c + c] : []), 2 * c + 8 * c * c + 8 * c + 4 * c * c + c]
  const withAttn = cfg.attention[0]
  return [
    { label: `ResNet block, ${c} → ${c}: norm, conv, time, norm, conv`, formula: '2C_{in} + (9C_{in}C + C) + (TC + C) + 2C + (9C^2 + C)', substitution: plus(res(c, c)), result: n(b.count('down_blocks.0.resnets.0')) },
    { label: `ResNet block after a concatenation, ${cin} → ${cl}: one more 1×1 shortcut`, formula: '\\dots + (C_{in} C + C)', substitution: plus(res(cin, cl)), result: n(b.count('up_blocks.0.resnets.0')) },
    ...(withAttn
      ? [{ label: `Transformer at ${c} channels: norm, 1×1 convs, self-attention${X ? ', cross-attention' : ''}, feed-forward`, formula: X ? '2C + 2(C^2 + C) + (4C^2 + 3C) + (2C^2 + 2 d_c C + 3C) + (12C^2 + 11C)' : '2C + 2(C^2 + C) + (4C^2 + 3C) + (12C^2 + 11C)', substitution: plus(tr), result: n(b.count('down_blocks.0.attentions.0')) }]
      : []),
  ]
}

const downTotals = (cfg: UNetConfig, b: Builder) => cfg.channels.map((_, i) => b.count(`down_blocks.${i}.`))

function conditioningSection(cfg: UNetConfig): ExplainSection {
  const firstAttention = cfg.attention.indexOf(true)
  const level = firstAttention === -1 ? cfg.channels.length - 1 : firstAttention
  const positions = (cfg.H / 2 ** level) * (cfg.W / 2 ** level)
  return {
    title: 'Conditioning',
    steps: [
      { label: 'Noise level: added inside every ResNet block', formula: 'h \\leftarrow h + W_t\\,\\mathrm{SiLU}(\\mathrm{MLP}(\\mathrm{PE}(t))) + b_t' },
      ...(cfg.context
        ? [
            { label: 'Prompt: cross-attention, queries from the image, keys and values from the text', formula: '\\mathrm{softmax}\\!\\left(\\frac{Q_{img} K_{text}^\\top}{\\sqrt{d_k}}\\right) V_{text}' },
            { label: `Attention map in the ${firstAttention === -1 ? 'mid block' : `level ${level + 1} down block`}`, formula: '(N, h, H_\\ell W_\\ell, S)', result: shapeTex([cfg.N, cfg.heads, positions, cfg.contextLength]) },
          ]
        : []),
    ],
  }
}

/* ----------------------------------- UNet2D ----------------------------------- */

const unet2d: LayerDef = {
  type: 'UNet2D',
  label: 'UNet2D',
  category: 'conv',
  description: 'Denoising U-Net of latent diffusion (Stable Diffusion): down path, mid block, up path with skip connections, time embedding, cross-attention to the text. Output shape = input shape.',
  params: unetParams,
  compute(input, p): ComputeResult {
    const cfg = readConfig('UNet2D', input, p)
    const b = new Builder(cfg)
    const time = timeEmbedding(b)
    const down = downPath(b)
    const mid = midBlock(b)
    const up = upPath(b, down.skips)
    const { nodes, edges } = merge(
      { nodes: inputs(cfg), edges: chain('x', 'conv_in') },
      time,
      down,
      mid,
      up,
      { nodes: [node('y', 'predicted noise', 'output', [input], [], '\\varepsilon_\\theta(x_t, t, c)', 'Same shape as the input: one noise value per input value.')], edges: chain('conv_out', 'y') },
    )
    const downs = downTotals(cfg, b)
    const ups = cfg.channels.map((_, j) => b.count(`up_blocks.${j}.`))
    const inCount = b.count('conv_in')
    const timeCount = b.count('time_embedding')
    const midCount = b.count('mid_block')
    const outCount = b.count('conv_norm_out') + b.count('conv_out')
    const all = [inCount, timeCount, ...downs, midCount, ...ups, outCount]
    return {
      output: [...input],
      params: b.params,
      explain: [
        { title: 'Dimensions', steps: [...pathSteps(cfg, down.skips), { label: 'Output (shape preserved)', formula: '(N, C, H, W)', result: shapeTex(input) }] },
        conditioningSection(cfg),
        denoisingSection,
        {
          title: 'Parameters',
          steps: [
            ...blockSteps(cfg, b),
            { label: 'Input convolution 3×3', formula: '9\\, C\\, C_1 + C_1', substitution: `9 \\cdot ${n(cfg.C)} \\cdot ${n(cfg.channels[0])} + ${n(cfg.channels[0])}`, result: n(inCount) },
            { label: 'Time embedding', formula: '(C_1 T + T) + (T^2 + T)', substitution: `(${n(cfg.channels[0])} \\cdot ${n(cfg.time)} + ${n(cfg.time)}) + (${n(cfg.time)}^2 + ${n(cfg.time)})`, result: n(timeCount) },
            { label: 'Down blocks', formula: '\\textstyle\\sum_i D_i', substitution: plus(downs), result: n(sum(downs)) },
            { label: 'Mid block (2 ResNet blocks, 1 transformer)', formula: 'M', result: n(midCount) },
            { label: 'Up blocks (larger: concatenated inputs, one more ResNet block)', formula: '\\textstyle\\sum_j U_j', substitution: plus(ups), result: n(sum(ups)) },
            { label: 'Output GroupNorm and convolution', formula: '2C_1 + (9\\, C_1 C + C)', result: n(outCount) },
            { label: 'Total', formula: '\\text{in} + \\text{time} + \\text{down} + \\text{mid} + \\text{up} + \\text{out}', substitution: plus([inCount, timeCount, sum(downs), midCount, sum(ups), outCount]), result: n(sum(all)) },
          ],
        },
      ],
      internals: {
        graphs: [
          {
            id: 'unet',
            title: 'Diffusion U-Net',
            subtitle: 'down to see the whole image, up to draw it; skips carry the details across',
            nodes,
            edges,
            repeat: 1,
            facts: [
              { label: 'Lowest resolution', tex: `${n(cfg.H / 2 ** (cfg.channels.length - 1))} \\times ${n(cfg.W / 2 ** (cfg.channels.length - 1))}` },
              { label: 'Skip connections', tex: n(down.skips.length) },
            ],
          },
        ],
      },
    }
  },
}

/* --------------------------------- ControlNet --------------------------------- */

/** A locked part of the U-Net drawn as one block: its own inputs, then the given nodes. */
function lockedGraph(id: string, title: string, cfg: UNetConfig, first: { to: string; shape: Shape; label: string }, part: Part, extra: Part = { nodes: [], edges: [] }): InternalGraph {
  const used = new Set(part.edges.map((e) => e.from))
  const nodes: InternalNode[] = [node('in', first.label, 'input', [first.shape])]
  if (used.has('time')) nodes.push(node('time', 'time embedding', 'input', [[cfg.N, cfg.time]]))
  if (used.has('text')) nodes.push(node('text', 'text tokens', 'input', [[cfg.N, cfg.contextLength, cfg.context]]))
  const ids = new Set([...nodes, ...part.nodes, ...extra.nodes].map((x) => x.id))
  return { id, title, nodes: [...nodes, ...part.nodes, ...extra.nodes], edges: [{ from: 'in', to: first.to }, ...part.edges, ...extra.edges].filter((e) => ids.has(e.from) && ids.has(e.to)), repeat: 1 }
}

const controlNet: LayerDef = {
  type: 'ControlNet',
  label: 'ControlNet',
  category: 'conv',
  description: 'A locked U-Net steered by a trainable copy of its encoder, which reads an image condition (edges, pose, depth) and acts through zero-initialized 1×1 convolutions.',
  params: [
    ...unetParams,
    { key: 'conditioning_channels', label: 'conditioning_channels', kind: 'int', default: 3, min: 1, help: 'Channels of the condition image (edge map, pose, depth map…).' },
    { key: 'hint_channels', label: 'hint_channels', kind: 'ints', default: [16, 32, 96, 256], min: 1, help: 'Channels of the small encoder of the condition. Each value after the first halves H and W: 4 values go from pixels to a latent 8 times smaller.' },
  ],
  compute(input, p): ComputeResult {
    const cfg = readConfig('ControlNet', input, p)
    const { N, H, W, channels } = cfg
    const c0 = channels[0]
    const cl = channels[channels.length - 1]
    const hintIn = p.conditioning_channels as number
    const hc = Array.isArray(p.hint_channels) ? p.hint_channels : [p.hint_channels as number]
    const f = 2 ** (hc.length - 1)

    // Locked U-Net: the original weights, frozen.
    const u = new Builder(cfg, 'unet.', false)
    const uTime = timeEmbedding(u)
    const uDown = downPath(u)
    const uMid = midBlock(u)
    const uUp = upPath(u, uDown.skips)

    // Trainable copy of conv_in, time embedding, down path and mid block.
    const t = new Builder(cfg, 'controlnet.', true)
    const tTime = timeEmbedding(t)
    const tDown: Encoder = downPath(t)
    const tMid = midBlock(t)

    // Condition encoder: pixels → resolution of the latent.
    const hintAt = (c: number, k: number): Shape => [N, c, (H * f) / 2 ** k, (W * f) / 2 ** k]
    const hintNodes: InternalNode[] = [
      node('x', 'condition image', 'input', [hintAt(hintIn, 0)]),
      node('c_in', 'conv 3×3, SiLU', 'linear', [hintAt(hc[0], 0)], t.op('controlnet_cond_embedding.conv_in', hc[0], hintIn, 3), `${hintIn} \\to ${hc[0]}`),
    ]
    hc.slice(1).forEach((c, i) => {
      hintNodes.push(
        node(`same${i}`, 'conv 3×3, SiLU', 'linear', [hintAt(hc[i], i)], t.op(`controlnet_cond_embedding.blocks.${2 * i}`, hc[i], hc[i], 3), `${hc[i]} \\to ${hc[i]}`),
        node(`down${i}`, 'conv 3×3, stride 2, SiLU', 'linear', [hintAt(c, i + 1)], t.op(`controlnet_cond_embedding.blocks.${2 * i + 1}`, c, hc[i], 3), `${hc[i]} \\to ${c}`),
      )
    })
    hintNodes.push(
      node('c_out', 'zero conv 3×3', 'linear', [hintAt(c0, hc.length - 1)], t.op('controlnet_cond_embedding.conv_out', c0, hc[hc.length - 1], 3), `${hc[hc.length - 1]} \\to ${c0}`, 'Initialized to zero.'),
      node('y', 'output', 'output', [hintAt(c0, hc.length - 1)]),
    )

    // One zero convolution per skip, plus one for the mid block.
    const zeroNodes = tDown.skips.flatMap((s, i) => [
      node(`s${i}`, `copy output ${i + 1}`, 'input', [s.shape]),
      node(`z${i}`, 'zero conv 1×1', 'linear', [s.shape], t.op(`controlnet_down_blocks.${i}`, s.shape[1], s.shape[1], 1), 'W x + b,\\ W = 0,\\ b = 0', 'Outputs zero before training.'),
      node(`r${i}`, `added to skip ${i + 1}`, 'output', [s.shape]),
    ])
    const midShape = t.map(channels.length - 1, cl)
    const skipShapes = tDown.skips.map((s) => s.shape)
    // Overview nodes show the first and the last skip only; the detail graph lists them all.
    const ends = [skipShapes[0], skipShapes[skipShapes.length - 1]]
    const listed = 'Shapes shown: first and last.'

    const copyDown: Part = { nodes: tDown.nodes.slice(1), edges: tDown.edges }
    const [copyConvIn] = tDown.nodes
    const frozen = 'Original weights, never updated: what the model already knows cannot be damaged.'
    const block = (id: string, label: string, shapes: Shape[], note: string, detail: InternalGraph) => node(id, label, 'block', shapes, [], undefined, note, { detail })
    const timeOf = (part: Part) => part.nodes[1].detail!
    const timeShape: Shape = [N, cfg.time]
    const text = cfg.context ? ['text'] : []
    const upWithSkips: Part = {
      nodes: [
        ...uDown.skips.filter((s, i, all) => all.findIndex((o) => o.from === s.from) === i).map((s) => node(s.from, `skips from ${s.from.replace('down', 'down ').replace('conv_in', 'conv in')}`, 'input', uDown.skips.filter((o) => o.from === s.from).map((o) => o.shape), [], undefined, 'Locked skip + output of its zero convolution.')),
        ...uUp.nodes,
      ],
      edges: uUp.edges,
    }

    const graph: InternalGraph = {
      id: 'controlnet',
      title: 'ControlNet',
      subtitle: 'locked U-Net on one side, trainable copy on the other, zero convolutions in between',
      nodes: [
        ...inputs(cfg),
        node('t', 't (timestep)', 'input', [[N]]),
        node('hint', 'condition image', 'input', [hintAt(hintIn, 0)], [], undefined, 'Edges, pose, depth map… at pixel resolution. It says where things go; the prompt says what they are.'),
        block('locked_time', 'locked: time embedding', [timeShape], frozen, timeOf(uTime)),
        block('locked_down', 'locked: down path', skipShapes.slice(-1), frozen, lockedGraph('locked_down', 'Locked down path', cfg, { to: 'conv_in', shape: latent(cfg), label: 'x_t' }, uDown)),
        block('locked_mid', 'locked: mid block', [midShape], frozen, uMid.nodes[0].detail!),
        block('hint_enc', 'condition encoder', [u.map(0, c0)], `Small CNN that brings the condition from ${H * f} × ${W * f} pixels to ${H} × ${W}.`, { id: 'hint_enc', title: 'Condition encoder', nodes: hintNodes, edges: chain(...hintNodes.map((x) => x.id)), repeat: 1 }),
        block('copy_time', 'copy: time embedding', [timeShape], 'Trainable copy.', timeOf(tTime)),
        { ...copyConvIn, id: 'copy_in', label: 'copy: conv 3×3 (in)' },
        node('add_hint', '+ condition', 'elementwise', [u.map(0, c0)], [], '\\mathrm{conv}(x_t) + \\mathrm{enc}(c_f)', 'The condition enters the copy here.'),
        block('copy_down', 'copy: down path', skipShapes.slice(-1), 'Starts as an exact copy of the locked weights, then learns to read the condition.', lockedGraph('copy_down', 'Trainable down path', cfg, { to: 'down0', shape: u.map(0, c0), label: 'x + condition' }, copyDown)),
        block('copy_mid', 'copy: mid block', [midShape], 'Trainable copy.', tMid.nodes[0].detail!),
        block('zero', `${skipShapes.length} zero convs`, ends, `${listed} One 1×1 convolution per skip, initialized to zero: at the first step the ControlNet changes nothing, then its influence grows from zero.`, {
          id: 'zero',
          title: 'Zero convolutions on the skips',
          nodes: zeroNodes,
          edges: skipShapes.flatMap((_, i) => chain(`s${i}`, `z${i}`, `r${i}`)),
          repeat: 1,
        }),
        node('zero_mid', 'zero conv (mid)', 'linear', [midShape], t.op('controlnet_mid_block', cl, cl, 1), 'W x + b,\\ W = 0,\\ b = 0', 'Same idea for the mid block.'),
        node('add_mid', '+ control', 'residual', [midShape], [], 'h_{mid} + \\mathcal{Z}(h^{copy}_{mid})'),
        node('add_skips', 'skips + control', 'residual', ends, [], 's_i + \\mathcal{Z}_i(s^{copy}_i)', `${listed} Every skip of the locked U-Net receives the matching output of the copy.`),
        block('locked_up', 'locked: up path', [latent(cfg)], frozen, lockedGraph('locked_up', 'Locked up path', cfg, { to: 'up0', shape: midShape, label: 'mid + control' }, { ...upWithSkips, edges: upWithSkips.edges.filter((e) => e.from !== 'mid') })),
        node('y', 'predicted noise', 'output', [latent(cfg)], [], '\\varepsilon_\\theta(x_t, t, c, c_f)', 'Same shape as the latent.'),
      ],
      edges: [
        ...chain('x', 'locked_down', 'locked_mid', 'add_mid', 'locked_up', 'y'),
        ...chain('x', 'copy_in', 'add_hint', 'copy_down', 'copy_mid', 'zero_mid', 'add_mid'),
        ...chain('hint', 'hint_enc', 'add_hint'),
        ...chain('copy_down', 'zero', 'add_skips'),
        { from: 'locked_down', to: 'add_skips', kind: 'residual', label: `${skipShapes.length} skips` },
        { from: 'add_skips', to: 'locked_up', kind: 'residual', label: `${skipShapes.length} skips` },
        { from: 't', to: 'locked_time' },
        { from: 't', to: 'copy_time' },
        ...['locked_down', 'locked_mid', 'locked_up'].flatMap((to) => ['locked_time', ...text].map((from) => ({ from, to }))),
        ...['copy_down', 'copy_mid'].flatMap((to) => ['copy_time', ...text].map((from) => ({ from, to }))),
      ],
      repeat: 1,
      facts: [
        { label: 'Before training', tex: '\\mathcal{Z}(\\cdot) = 0 \\Rightarrow \\text{output} = \\text{original U-Net}' },
        { label: 'Zero convolutions', tex: `${n(skipShapes.length)} + 1 = ${n(skipShapes.length + 1)}` },
      ],
    }

    const copy = sum(['conv_in', 'time_embedding', 'down_blocks.', 'mid_block'].map((k) => t.count(k)))
    const hint = t.count('controlnet_cond_embedding')
    const zero = t.count('controlnet_down_blocks') + t.count('controlnet_mid_block')
    const lockedTotal = sum(u.params.map((g) => g.count))
    const trainable = sum(t.params.map((g) => g.count))
    return {
      output: [...input],
      params: [...t.params, ...u.params],
      explain: [
        {
          title: 'Dimensions',
          steps: [
            { label: 'Second input: condition image, in pixels', formula: `(N, C_f, ${f}H, ${f}W)`, result: shapeTex(hintAt(hintIn, 0)) },
            { label: 'After the condition encoder', formula: '(N, C_1, H, W)', result: shapeTex(u.map(0, c0)) },
            ...pathSteps(cfg, uDown.skips),
            { label: 'Output (shape preserved)', formula: '(N, C, H, W)', result: shapeTex(input) },
          ],
        },
        {
          title: 'Locked copy and trainable copy',
          steps: [
            { label: 'Locked block Θ, trainable copy Θ_c, zero convolutions Z', formula: 'y = F(x; \\Theta) + \\mathcal{Z}_2\\big(F(x + \\mathcal{Z}_1(c_f);\\ \\Theta_c)\\big)' },
            { label: 'At the first step the output is that of the original model', formula: '\\mathcal{Z}_1 = \\mathcal{Z}_2 = 0 \\ \\Rightarrow\\ y = F(x; \\Theta)' },
            { label: 'Yet a zero convolution can learn: its gradient is not zero', formula: '\\frac{\\partial (W x + b)}{\\partial W} = x \\ne 0,\\quad \\frac{\\partial (W x + b)}{\\partial x} = W = 0 \\text{ (first step only)}' },
          ],
        },
        conditioningSection(cfg),
        {
          title: 'Parameters',
          steps: [
            { label: 'Locked U-Net (frozen, listed as non-trainable)', formula: '\\Theta', result: n(lockedTotal) },
            { label: 'Trainable copy: conv in, time embedding, down path, mid block', formula: '\\Theta_c', result: n(copy) },
            { label: 'Condition encoder', formula: '\\text{3×3 convolutions}', result: n(hint) },
            { label: 'Zero convolutions 1×1, skips and mid block', formula: '\\textstyle\\sum_i (C_i^2 + C_i)', substitution: plus([...skipShapes.map((s) => s[1] ** 2 + s[1]), cl * cl + cl]), result: n(zero) },
            { label: 'Total trainable', formula: '\\text{copy} + \\text{encoder} + \\text{zero convs}', substitution: plus([copy, hint, zero]), result: n(trainable) },
          ],
        },
      ],
      internals: { graphs: [graph] },
    }
  },
}

export const unetLayers: LayerDef[] = [unet2d, controlNet]
