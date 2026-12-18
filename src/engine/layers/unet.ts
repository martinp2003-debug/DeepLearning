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
  { key: 'block_out_channels', label: 'block_out_channels', kind: 'ints', default: [320, 640, 1280, 1280], min: 1, help: 'Number of channels at each resolution level, from finest to coarsest. Each level after the first halves H and W, so the network trades pixels for richer features.' },
  { key: 'layers_per_block', label: 'layers_per_block', kind: 'int', default: 2, min: 1, help: 'Number of ResNet blocks per level on the way down. The way up uses one more per level, because it must also read the skip saved by the downsampling or input convolution.' },
  { key: 'attention_levels', label: 'attention_levels', kind: 'ints', default: [1, 1, 1, 0], min: 0, max: 1, help: 'One value per level: 1 adds a transformer (attention) after each ResNet block, 0 leaves it out. The middle block always has one.' },
  { key: 'cross_attention_dim', label: 'cross_attention_dim', kind: 'int', default: 768, min: 0, help: 'Size of the vector that represents one token of the prompt: 768 for the CLIP text encoder of Stable Diffusion v1. 0 removes cross-attention, so the network ignores text.' },
  { key: 'context_length', label: 'context_length', kind: 'int', default: 77, min: 1, help: 'Number of text tokens. Changes the attention matrices, not the parameters.' },
  { key: 'num_heads', label: 'num_heads', kind: 'int', default: 8, min: 1, help: 'Number of attention heads. Each level splits its own channels between them, so this must divide the channels of every level with attention.' },
  { key: 'norm_num_groups', label: 'norm_num_groups', kind: 'int', default: 32, min: 1, help: 'Number of channel groups in every GroupNorm; each group is normalized on its own. It must divide every value of block_out_channels.' },
  { key: 'time_embedding_dim', label: 'time_embedding_dim', kind: 'int', default: 0, min: 0, help: 'Size T of the vector that tells every block how noisy the image is. 0 uses the standard choice, 4 × the channels of the first level.' },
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
  const x = node('x', 'x_t (noisy latent)', 'input', [latent(cfg)], [], 'x_t = \\sqrt{\\bar\\alpha_t}\\, x_0 + \\sqrt{1 - \\bar\\alpha_t}\\, \\varepsilon', 'The image to clean: a clean image x_0 mixed with random noise ε. In Stable Diffusion it is not made of pixels but is a latent, an image compressed by a separate network.')
  return cfg.context ? [x, node('text', 'text tokens', 'input', [[cfg.N, cfg.contextLength, cfg.context]], [], 'c \\in \\mathbb{R}^{N \\times S \\times d_c}', 'The prompt, as one vector of size d_c per token. A separate text encoder produces it, so its parameters are not counted in this layer.')] : [x]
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
    { label: 'Number of skips (L levels, n ResNet blocks each): one for the input convolution, one per ResNet block, one per downsampling', formula: '1 + L \\cdot n + (L - 1)', substitution: `1 + ${channels.length} \\cdot ${layers} + ${channels.length - 1}`, result: n(skips.length) },
    { label: 'First skip read on the way up: its channels are placed next to the current ones, so the sizes add up', formula: 'C_{in} = C_{prev} + C_{skip}', substitution: `${n(last)} + ${n(s)}`, result: n(last + s) },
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
    { label: `One ResNet block, ${c} → ${c} channels: GroupNorm, 3×3 convolution, time projection, GroupNorm, 3×3 convolution`, formula: '2C_{in} + (9C_{in}C + C) + (TC + C) + 2C + (9C^2 + C)', substitution: plus(res(c, c)), result: n(b.count('down_blocks.0.resnets.0')) },
    { label: `ResNet block after a skip, ${cin} → ${cl} channels: a 1×1 convolution is added so the shortcut has the right size`, formula: '\\dots + (C_{in} C + C)', substitution: plus(res(cin, cl)), result: n(b.count('up_blocks.0.resnets.0')) },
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
      { label: 'Noise level t: turned into a vector (PE, then MLP), projected to one number per channel and added in every ResNet block', formula: 'h \\leftarrow h + W_t\\,\\mathrm{SiLU}(\\mathrm{MLP}(\\mathrm{PE}(t))) + b_t' },
      ...(cfg.context
        ? [
            { label: 'Prompt: in cross-attention, each image position (query) looks up the prompt tokens (keys and values)', formula: '\\mathrm{softmax}\\!\\left(\\frac{Q_{img} K_{text}^\\top}{\\sqrt{d_k}}\\right) V_{text}' },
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
  description: 'Predicts the noise contained in an image, guided by the noise level and a text prompt: the core of Stable Diffusion. The output has the same shape as the input, one noise value per input value.',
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
      { nodes: [node('y', 'predicted noise', 'output', [input], [], '\\varepsilon_\\theta(x_t, t, c)', 'The noise ε that the network believes was added, one value per input value. The sampler subtracts part of it, then runs the network again on the cleaner result.')], edges: chain('conv_out', 'y') },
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
            { label: 'Up blocks (larger than the down blocks: their inputs include the skips, and they have one more ResNet block)', formula: '\\textstyle\\sum_j U_j', substitution: plus(ups), result: n(sum(ups)) },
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
            subtitle: 'This network looks at a noisy image and predicts the noise in it. The down path shrinks the image so that each position sees a wider area and can recognize what is there. The up path returns to full size, and skip connections hand it the fine details that were lost while shrinking. Open a block to see its ResNet and attention layers.',
            nodes,
            edges,
            repeat: 1,
            facts: [
              { label: 'Lowest resolution', tex: `${n(cfg.H / 2 ** (cfg.channels.length - 1))} \\times ${n(cfg.W / 2 ** (cfg.channels.length - 1))}`, note: `H and W are halved ${cfg.channels.length - 1} times. At this size one position summarizes a large part of the image.` },
              { label: 'Skip connections', tex: n(down.skips.length), note: `1 from the input convolution, ${cfg.channels.length * cfg.layers} from the ResNet blocks and ${cfg.channels.length - 1} from the downsamplings.` },
            ],
          },
        ],
      },
    }
  },
}

/* --------------------------------- ControlNet --------------------------------- */

/** A locked part of the U-Net drawn as one block: its own inputs, then the given nodes. */
/** Introduction of each path opened from the ControlNet diagram, by graph id. */
const PATH_SUBTITLES: Record<string, string> = {
  locked_down: 'The original down path, with frozen weights. It reads the noisy latent exactly as before and saves one skip per block for the up path.',
  copy_down: 'The trainable copy of the down path. It starts with the same weights but reads the latent plus the encoded condition, and learns to turn the condition into features that the frozen U-Net understands.',
  locked_up: 'The original up path, with frozen weights. It receives skips to which the control signal was added, so it draws an image that follows the condition without having learned anything new.',
}

function lockedGraph(id: string, title: string, cfg: UNetConfig, first: { to: string; shape: Shape; label: string }, part: Part, extra: Part = { nodes: [], edges: [] }): InternalGraph {
  const used = new Set(part.edges.map((e) => e.from))
  const nodes: InternalNode[] = [node('in', first.label, 'input', [first.shape])]
  if (used.has('time')) nodes.push(node('time', 'time embedding', 'input', [[cfg.N, cfg.time]], [], undefined, 'A vector that says how noisy the image is. Every ResNet block of this path reads it.'))
  if (used.has('text')) nodes.push(node('text', 'text tokens', 'input', [[cfg.N, cfg.contextLength, cfg.context]], [], undefined, 'The prompt, one vector per token. The cross-attention blocks of this path read it.'))
  const ids = new Set([...nodes, ...part.nodes, ...extra.nodes].map((x) => x.id))
  return { id, title, subtitle: PATH_SUBTITLES[id], nodes: [...nodes, ...part.nodes, ...extra.nodes], edges: [{ from: 'in', to: first.to }, ...part.edges, ...extra.edges].filter((e) => ids.has(e.from) && ids.has(e.to)), repeat: 1 }
}

const controlNet: LayerDef = {
  type: 'ControlNet',
  label: 'ControlNet',
  category: 'conv',
  description: 'Makes a pretrained diffusion U-Net follow an image such as an edge map, a pose or a depth map. The U-Net stays frozen; only a copy of its encoder is trained, and it starts with no effect on the output.',
  params: [
    ...unetParams,
    { key: 'conditioning_channels', label: 'conditioning_channels', kind: 'int', default: 3, min: 1, help: 'Number of channels of the image that guides the generation (edges, pose, depth map): 3 for an RGB picture.' },
    { key: 'hint_channels', label: 'hint_channels', kind: 'ints', default: [16, 32, 96, 256], min: 1, help: 'Channels of the small encoder that reads the condition image. Each value after the first halves H and W, so 4 values divide the size by 8, from pixels to the latent.' },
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
      node('x', 'condition image', 'input', [hintAt(hintIn, 0)], [], undefined, 'The image that guides the generation, at full pixel resolution.'),
      node('c_in', 'conv 3×3, SiLU', 'linear', [hintAt(hc[0], 0)], t.op('controlnet_cond_embedding.conv_in', hc[0], hintIn, 3), `${hintIn} \\to ${hc[0]}`, 'Detects simple patterns of the condition, such as lines and borders, at full resolution.'),
    ]
    hc.slice(1).forEach((c, i) => {
      hintNodes.push(
        node(`same${i}`, 'conv 3×3, SiLU', 'linear', [hintAt(hc[i], i)], t.op(`controlnet_cond_embedding.blocks.${2 * i}`, hc[i], hc[i], 3), `${hc[i]} \\to ${hc[i]}`, 'Refines the features without changing the size.'),
        node(`down${i}`, 'conv 3×3, stride 2, SiLU', 'linear', [hintAt(c, i + 1)], t.op(`controlnet_cond_embedding.blocks.${2 * i + 1}`, c, hc[i], 3), `${hc[i]} \\to ${c}`, 'Halves H and W by moving the filter two pixels at a time, and uses more channels to keep the information.'),
      )
    })
    hintNodes.push(
      node('c_out', 'zero conv 3×3', 'linear', [hintAt(c0, hc.length - 1)], t.op('controlnet_cond_embedding.conv_out', c0, hc[hc.length - 1], 3), `${hc[hc.length - 1]} \\to ${c0}`, 'The weights and biases start at 0, so the condition has no effect at first. Training then decides how much of it enters the copy.'),
      node('y', 'output', 'output', [hintAt(c0, hc.length - 1)]),
    )

    // One zero convolution per skip, plus one for the mid block.
    const zeroNodes = tDown.skips.flatMap((s, i) => [
      node(`s${i}`, `copy output ${i + 1}`, 'input', [s.shape], [], undefined, 'Features computed by the trainable copy at this level.'),
      node(`z${i}`, 'zero conv 1×1', 'linear', [s.shape], t.op(`controlnet_down_blocks.${i}`, s.shape[1], s.shape[1], 1), 'W x + b,\\ W = 0,\\ b = 0', 'A 1×1 convolution whose weights and biases start at 0, so it outputs 0 at step 0. It can still learn, because the gradient of its weights depends on its input, which is not 0.'),
      node(`r${i}`, `added to skip ${i + 1}`, 'output', [s.shape], [], undefined, 'The control signal. It is added to the skip that the frozen encoder saved with the same shape.'),
    ])
    const midShape = t.map(channels.length - 1, cl)
    const skipShapes = tDown.skips.map((s) => s.shape)
    // Overview nodes show the first and the last skip only; the detail graph lists them all.
    const ends = [skipShapes[0], skipShapes[skipShapes.length - 1]]
    const listed = 'Only the first and last shapes are shown.'

    const copyDown: Part = { nodes: tDown.nodes.slice(1), edges: tDown.edges }
    const [copyConvIn] = tDown.nodes
    const frozen = 'These are the original pretrained weights. They are frozen (never updated), so what the model already knows about images cannot be damaged by the new training.'
    const block = (id: string, label: string, shapes: Shape[], note: string, detail: InternalGraph) => node(id, label, 'block', shapes, [], undefined, note, { detail })
    const timeOf = (part: Part) => part.nodes[1].detail!
    const timeShape: Shape = [N, cfg.time]
    const text = cfg.context ? ['text'] : []
    const upWithSkips: Part = {
      nodes: [
        ...uDown.skips.filter((s, i, all) => all.findIndex((o) => o.from === s.from) === i).map((s) => node(s.from, `skips from ${s.from.replace('down', 'down ').replace('conv_in', 'conv in')}`, 'input', uDown.skips.filter((o) => o.from === s.from).map((o) => o.shape), [], undefined, 'The skip saved by the frozen encoder, plus the control signal that the matching zero convolution adds to it.')),
        ...uUp.nodes,
      ],
      edges: uUp.edges,
    }

    const graph: InternalGraph = {
      id: 'controlnet',
      title: 'ControlNet',
      subtitle: 'ControlNet adds spatial control (edges, pose, depth) to a pretrained U-Net without damaging it. The original U-Net is frozen; only a copy of its encoder and middle block is trained, because that is the part that reads an image and turns it into features. The copy sends its features back through zero convolutions, 1×1 convolutions whose weights and biases start at 0. The output is therefore exactly the original one at step 0, and training raises the influence of the copy little by little.',
      nodes: [
        ...inputs(cfg),
        node('t', 't (timestep)', 'input', [[N]], [], undefined, 'The step of the diffusion process, one integer per image. It tells both networks how much noise to expect.'),
        node('hint', 'condition image', 'input', [hintAt(hintIn, 0)], [], undefined, 'An edge map, a pose or a depth map, at pixel resolution. This image says where things go, while the prompt says what they are.'),
        block('locked_time', 'locked: time embedding', [timeShape], frozen, timeOf(uTime)),
        block('locked_down', 'locked: down path', skipShapes.slice(-1), frozen, lockedGraph('locked_down', 'Locked down path', cfg, { to: 'conv_in', shape: latent(cfg), label: 'x_t' }, uDown)),
        block('locked_mid', 'locked: mid block', [midShape], frozen, uMid.nodes[0].detail!),
        block('hint_enc', 'condition encoder', [u.map(0, c0)], `A small stack of convolutions that shrinks the condition from ${H * f} × ${W * f} pixels to ${H} × ${W}, the size of the latent, so that the two can be added position by position.`, { id: 'hint_enc', title: 'Condition encoder', subtitle: 'The condition is an image in pixels, but the U-Net works on a latent 8 times smaller by default. These convolutions shrink the condition until both have the same size. The last one starts at 0, so the condition has no effect before training.', nodes: hintNodes, edges: chain(...hintNodes.map((x) => x.id)), repeat: 1 }),
        block('copy_time', 'copy: time embedding', [timeShape], 'A trainable copy of the time embedding. The copy needs its own, because how strongly to follow the condition can depend on the noise level.', timeOf(tTime)),
        { ...copyConvIn, id: 'copy_in', label: 'copy: conv 3×3 (in)' },
        node('add_hint', '+ condition', 'elementwise', [u.map(0, c0)], [], '\\mathrm{conv}(x_t) + \\mathrm{enc}(c_f)', 'The encoded condition is added to the features of the noisy latent. This is the only place where the condition enters, and it has the same shape (N, C_1, H, W).'),
        block('copy_down', 'copy: down path', skipShapes.slice(-1), 'It starts as an exact copy of the frozen encoder, so it already understands images. Training teaches it to read the condition as well.', lockedGraph('copy_down', 'Trainable down path', cfg, { to: 'down0', shape: u.map(0, c0), label: 'x + condition' }, copyDown)),
        block('copy_mid', 'copy: mid block', [midShape], 'A trainable copy of the middle block, where each position sees the widest area. Its output goes back to the frozen U-Net through one last zero convolution.', tMid.nodes[0].detail!),
        block('zero', `${skipShapes.length} zero convs`, ends, `One 1×1 convolution per skip connection, with weights and biases that start at 0. At step 0 the ControlNet changes nothing, then its influence grows as training moves these weights away from 0. ${listed}`, {
          id: 'zero',
          title: 'Zero convolutions on the skips', subtitle: 'Each row is one connection between the trainable copy and the frozen U-Net. The convolution in the middle starts at 0, so nothing passes at first. Training opens each connection as much as it is useful.',
          nodes: zeroNodes,
          edges: skipShapes.flatMap((_, i) => chain(`s${i}`, `z${i}`, `r${i}`)),
          repeat: 1,
        }),
        node('zero_mid', 'zero conv (mid)', 'linear', [midShape], t.op('controlnet_mid_block', cl, cl, 1), 'W x + b,\\ W = 0,\\ b = 0', 'The same mechanism for the middle block: a 1×1 convolution that starts at 0 and controls how much of the copy reaches the frozen U-Net.'),
        node('add_mid', '+ control', 'residual', [midShape], [], 'h_{mid} + \\mathcal{Z}(h^{copy}_{mid})', 'The control signal of the copy is added to the output of the frozen middle block. At step 0 it is 0, so nothing changes.'),
        node('add_skips', 'skips + control', 'residual', ends, [], 's_i + \\mathcal{Z}_i(s^{copy}_i)', `Each skip of the frozen U-Net receives the control signal computed at the same resolution. The frozen decoder then reads these corrected skips. ${listed}`),
        block('locked_up', 'locked: up path', [latent(cfg)], frozen, lockedGraph('locked_up', 'Locked up path', cfg, { to: 'up0', shape: midShape, label: 'mid + control' }, { ...upWithSkips, edges: upWithSkips.edges.filter((e) => e.from !== 'mid') })),
        node('y', 'predicted noise', 'output', [latent(cfg)], [], '\\varepsilon_\\theta(x_t, t, c, c_f)', 'The predicted noise, with the same shape as the latent. Removing it now produces an image that follows the condition.'),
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
        { label: 'At training step 0', tex: '\\mathcal{Z}(h) = 0', note: 'Z is a zero convolution and h any feature map of the copy. Nothing is added to the frozen U-Net, so the output is exactly that of the original model.' },
        { label: 'Zero convolutions', tex: `${n(skipShapes.length)} + 1 = ${n(skipShapes.length + 1)}`, note: `${skipShapes.length} = one for each skip connection of the encoder, + 1 for the middle block.` },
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
            { label: 'Second input: the condition image, in pixels (C_f channels)', formula: `(N, C_f, ${f}H, ${f}W)`, result: shapeTex(hintAt(hintIn, 0)) },
            { label: 'After the condition encoder', formula: '(N, C_1, H, W)', result: shapeTex(u.map(0, c0)) },
            ...pathSteps(cfg, uDown.skips),
            { label: 'Output (shape preserved)', formula: '(N, C, H, W)', result: shapeTex(input) },
          ],
        },
        {
          title: 'Locked copy and trainable copy',
          steps: [
            { label: 'F is the network block, Θ its frozen weights, Θ_c the trainable copy, Z₁ and Z₂ zero convolutions, c_f the condition', formula: 'y = F(x; \\Theta) + \\mathcal{Z}_2\\big(F(x + \\mathcal{Z}_1(c_f);\\ \\Theta_c)\\big)' },
            { label: 'At step 0 both zero convolutions output 0, so the result is exactly that of the original model', formula: '\\mathcal{Z}_1 = \\mathcal{Z}_2 = 0 \\ \\Rightarrow\\ y = F(x; \\Theta)' },
            { label: 'A zero convolution can still learn: the gradient of its weights is its input x, which is not 0', formula: '\\frac{\\partial (W x + b)}{\\partial W} = x \\ne 0,\\quad \\frac{\\partial (W x + b)}{\\partial x} = W = 0 \\text{ (first step only)}' },
          ],
        },
        conditioningSection(cfg),
        {
          title: 'Parameters',
          steps: [
            { label: 'Locked U-Net (frozen, listed as non-trainable)', formula: '\\Theta', result: n(lockedTotal) },
            { label: 'Trainable copy of the input convolution, time embedding, down path and middle block', formula: '\\Theta_c', result: n(copy) },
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
