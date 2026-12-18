import { n } from '../tex'
import { DimensionError, type ExplainStep, type LayerDef, type Shape } from '../types'
import { bool, choice, imageShape, imageWith, int, shapeStep, type Tensor, VisionGraph } from './vision-graph'

interface ResidualOptions {
  planes: number
  stride: number
  groups: number
  width: number
  reduction: number
  shortcut: string
  bottleneck: boolean
}

function convNorm(g: VisionGraph, id: string, label: string, x: Tensor, channels: number, kernel: number, stride = 1, groups = 1) {
  const y = g.conv(id, label, x, channels, kernel, stride, Math.floor(kernel / 2), false, groups)
  return g.op(`${id}_bn`, 'Batch norm', 'norm', y, 'BatchNorm2d')
}

function normalizedConv(g: VisionGraph, id: string, label: string, input: Tensor, channels: number, kernel: number,
  stride = 1, groups = 1, activation?: string, subtitle?: string) {
  const child = new VisionGraph(g.ctx, `${g.prefix}${id}.`)
  const x = child.show('x', 'Input', 'input', input.shape)
  const norm = convNorm(child, 'conv', label, x, channels, kernel, stride, groups)
  const y = activation ? child.activate('activation', norm, activation) : norm
  const grouped = groups > 1 && groups !== input.shape[1]
  return g.block(id, label, [input], child, y, subtitle, grouped ? {
    channelGroups: groups,
    note: 'The channels are split into separate groups, and each filter only reads the channels of its own group. With G groups, the convolution needs G times fewer weights.',
  } : undefined)
}

function squeezeExcite(g: VisionGraph, input: Tensor, squeezeChannels: number, activation: string) {
  const squeeze = g.op('squeeze', 'Squeeze', 'elementwise', input, 'AdaptiveAvgPool2d', { output_size: 1 },
    { note: 'Averages each channel over the whole image. The result is one number per channel that says how present this feature is.' })
  const reduce = g.conv('se_reduce', 'Reduce', squeeze, squeezeChannels, 1, 1, 0, true, 1, { note: 'Compresses the channel averages into a few values. This keeps the branch cheap and forces it to learn how channels relate to each other.' })
  const hidden = g.activate('se_act', reduce, activation)
  const expand = g.conv('se_expand', 'Expand', hidden, input.shape[1], 1, 1, 0, true, 1, { note: 'Returns to one value per channel. The sigmoid that follows turns each one into a gate between 0 and 1.' })
  const gate = g.activate('excite', expand, 'Sigmoid gate')
  return g.show('scale', 'Scale channels', 'elementwise', input.shape, [input, gate], {
    formula: 'y_{n,c,h,w}=x_{n,c,h,w}\\,s_{n,c,1,1}', note: 'Multiplies each channel by its gate. Channels that matter for this image stay strong, the others fade.',
  })
}

function seBranch(g: VisionGraph, input: Tensor, channels: number, activation: string) {
  const child = new VisionGraph(g.ctx, `${g.prefix}se.`)
  const x = child.show('x', 'Feature map', 'input', input.shape)
  const y = squeezeExcite(child, x, channels, activation)
  return g.block('se', 'Squeeze → excite → scale', [input], child, y, 'This branch lets the network choose which channels matter for the current image. It averages each channel (squeeze), computes one gate per channel from these averages (excite), then multiplies the channels by their gates (scale).')
}

export function residual(g: VisionGraph, input: Tensor, o: ResidualOptions): Tensor {
  const channels = o.planes * (o.bottleneck ? 4 : 1)
  const width = Math.floor(o.planes * o.width / 64) * o.groups
  if (o.bottleneck && width < o.groups) throw new DimensionError('The bottleneck width is zero. Increase planes or width_per_group.')
  const needsProjection = o.stride !== 1 || input.shape[1] !== channels
  if (o.shortcut === 'identity' && needsProjection) {
    throw new DimensionError('An identity shortcut needs equal input and output shapes. Use auto or projection.')
  }
  const project = o.shortcut === 'projection' || needsProjection
  let x = input
  if (o.bottleneck) {
    x = normalizedConv(g, 'conv1', '1×1 reduce', x, width, 1, 1, 1, 'ReLU', 'A 1×1 convolution mixes the channels at each position and reduces their number. The 3×3 convolution that follows then needs far fewer weights: its cost grows with input channels × output channels × 9.')
    x = normalizedConv(g, 'conv2', o.groups > 1 ? '3×3 grouped' : '3×3 spatial', x, width, 3, o.stride, o.groups, 'ReLU', 'The only step that looks at neighbouring positions. It works on the reduced number of channels, which keeps it cheap. With stride 2 it also halves H and W.')
    x = normalizedConv(g, 'conv3', '1×1 expand', x, channels, 1, 1, 1, undefined, 'A second 1×1 convolution returns to 4 × planes channels, so the result can be added to the shortcut. There is no ReLU here: it comes after the sum.')
  } else {
    x = normalizedConv(g, 'conv1', '3×3 spatial', x, channels, 3, o.stride, 1, 'ReLU', 'The first 3×3 convolution detects local patterns. With stride 2 it also halves H and W.')
    x = normalizedConv(g, 'conv2', '3×3 spatial', x, channels, 3, 1, 1, undefined, 'The second 3×3 convolution refines the result and widens the area seen by each position to 5×5. The ReLU comes after the sum.')
  }
  if (o.reduction > 0) x = seBranch(g, x, Math.max(1, Math.floor(channels / o.reduction)), 'ReLU')
  const skip = project ? normalizedConv(g, 'shortcut', '1×1 shortcut', input, channels, 1, o.stride, 1, undefined, 'The sum needs two tensors of the same shape. This 1×1 convolution gives the input the right number of channels and the right resolution.') : input
  if (project) g.edges.find((edge) => edge.to === 'shortcut')!.kind = 'residual'
  const add = g.show('sum', 'Add shortcut', 'residual', x.shape, [x], { formula: 'y=F(x)+S(x)', note: 'Adds the input (the shortcut S) to the result of the convolutions (F). The block only learns a correction, and gradients can reach early layers directly, which makes very deep networks trainable.' })
  g.edges.push({ from: skip.id, to: add.id, kind: 'residual' })
  return g.activate('out', add, 'ReLU')
}

/** Channel and spatial transitions of a residual block, as formula + substitution + result. */
function residualDimensions(input: Shape, o: ResidualOptions, output: Shape): ExplainStep[] {
  const [, , h, w] = input
  const channels = o.planes * (o.bottleneck ? 4 : 1)
  const width = Math.floor(o.planes * o.width / 64) * o.groups
  const project = o.shortcut === 'projection' || o.stride !== 1 || input[1] !== channels
  const steps: ExplainStep[] = []
  if (o.bottleneck) {
    steps.push({
      label: o.groups > 1 ? 'Width of the grouped 3×3 stage' : 'Width of the 3×3 stage',
      formula: '\\lfloor \\text{planes}\\cdot\\frac{\\text{width\\_per\\_group}}{64}\\rfloor\\cdot G',
      substitution: `\\lfloor ${n(o.planes)}\\cdot\\frac{${n(o.width)}}{64}\\rfloor\\cdot ${n(o.groups)}`,
      result: n(width),
    })
  }
  steps.push(
    {
      label: 'Output channels',
      formula: o.bottleneck ? 'C_{out} = 4\\cdot\\text{planes}' : 'C_{out} = \\text{planes}',
      substitution: o.bottleneck ? `4\\cdot ${n(o.planes)}` : n(o.planes),
      result: n(channels),
    },
    {
      label: 'Output size (3×3 convolution with padding 1)',
      formula: '(H_{out}, W_{out}) = \\left(\\left\\lceil \\frac{H}{s}\\right\\rceil, \\left\\lceil \\frac{W}{s}\\right\\rceil\\right)',
      substitution: `\\left(\\left\\lceil \\frac{${n(h)}}{${o.stride}}\\right\\rceil, \\left\\lceil \\frac{${n(w)}}{${o.stride}}\\right\\rceil\\right)`,
      result: `(${n(output[2])}, ${n(output[3])})`,
    },
    shapeStep('Shape before and after the block', '(C_{in}, H, W) \\to (C_{out}, H_{out}, W_{out})', input.slice(1), output.slice(1)),
    {
      label: project ? 'Shortcut: 1×1 convolution + BatchNorm, because the shape changes' : 'Shortcut: identity, the shape is unchanged',
      formula: project ? 'y = F(x) + \\operatorname{BN}(W_s \\ast x)' : 'y = F(x) + x',
      result: project ? '\\text{projection}' : '\\text{identity}',
    },
  )
  return steps
}

export const RESNET50_STAGES = [[64, 3], [128, 4], [256, 6], [512, 3]] as const

export function residualStage(parent: VisionGraph, input: Tensor, stage: number) {
  const [planes, count] = RESNET50_STAGES[stage]
  const id = `c${stage + 2}`
  const g = new VisionGraph(parent.ctx, `${parent.prefix}${id}.`)
  let x = g.show('x', 'Input', 'input', input.shape)
  for (let index = 0; index < count; index++) {
    const blockId = `b${index + 1}`
    const child = new VisionGraph(g.ctx, `${g.prefix}${blockId}.`)
    const source = child.show('x', 'Input', 'input', x.shape)
    const y = residual(child, source, {
      planes, stride: stage > 0 && index === 0 ? 2 : 1, groups: 1, width: 64,
      reduction: 0, shortcut: 'auto', bottleneck: true,
    })
    x = g.block(blockId, `Bottleneck ${index + 1}`, [x], child, y)
  }
  return parent.block(id, id.toUpperCase(), [input], g, x, 'One stage of the ResNet-50 backbone. Its first block halves H and W and increases the channels; the following blocks refine the features at constant size.')
}

function residualDef(bottleneck: boolean): LayerDef {
  const type = bottleneck ? 'Bottleneck' : 'BasicBlock'
  return {
    type, label: bottleneck ? type : 'Basic block', category: 'conv',
    description: bottleneck ? 'The block of deep ResNets: a 1×1 convolution reduces the channels, a 3×3 one filters cheaply, and a 1×1 one expands them again. The input is added to the result.' : 'The block of shallow ResNets: two 3×3 convolutions whose result is added to the input. The block learns a correction, so deep networks stay trainable.',
    params: [
      int('planes', 64, 1, bottleneck ? 'Base width of the block. The 3×3 convolution works at this width, and the output has 4 × planes channels.' : 'Number of output channels, used by both 3×3 convolutions.'),
      { ...int('stride', 1, 1, '1 keeps H and W; 2 halves them. The shortcut uses the same stride, so that both sides of the sum match.'), max: 2 },
      ...(bottleneck ? [int('groups', 1, 1, 'Splits the 3×3 convolution into this many independent groups. ResNeXt uses 32: each filter reads fewer channels, so the block can be wider for the same cost.'), int('width_per_group', 64, 1, 'Channels of each group of the 3×3 convolution when planes = 64; they grow in proportion to planes. 64 for ResNet, 4 for ResNeXt 32×4d.')] : []),
      int('se', 0, 0, 'Adds a small branch that learns how much each channel matters for the current image (squeeze-and-excitation). The value is how much the branch compresses the channels, usually 16; 0 removes it.'),
      choice('shortcut', 'auto', ['auto', 'projection', 'identity'], 'How the input reaches the sum. identity adds it unchanged, projection passes it through a 1×1 convolution, and auto uses the projection only when the shapes differ.'),
    ],
    compute(input, p, ctx) {
      const g = new VisionGraph(ctx)
      const x = g.show('x', 'Input', 'input', imageShape(input, type))
      const groups = bottleneck ? p.groups as number : 1
      const y = residual(g, x, {
        planes: p.planes as number, stride: p.stride as number, groups,
        width: bottleneck ? p.width_per_group as number : 64,
        reduction: p.se as number, shortcut: p.shortcut as string, bottleneck,
      })
      const options: ResidualOptions = {
        planes: p.planes as number, stride: p.stride as number, groups,
        width: bottleneck ? p.width_per_group as number : 64,
        reduction: p.se as number, shortcut: p.shortcut as string, bottleneck,
      }
      const dimensions = [
        ...(groups > 1 ? [{ label: 'Number of groups G of the 3×3 convolution (called cardinality in the ResNeXt paper)', formula: 'G', result: n(groups) }] : []),
        ...residualDimensions(x.shape, options, y.shape),
      ]
      return g.finish(type, bottleneck ? type : 'Basic block', y, undefined, dimensions, undefined, bottleneck ? 'A 3×3 convolution on many channels is expensive. The bottleneck first reduces the channels with a 1×1 convolution, filters with the 3×3 one on this smaller number, then expands again. With 256 channels reduced to 64, the weights fall from 589 824 to 69 632. The shortcut adds the input to the result.' : 'Two 3×3 convolutions compute a correction F(x), and the shortcut adds the input x to it. If the best thing to do is nothing, the block only has to output zeros. This is what allows networks with many layers to train.')
    },
  }
}

const MBCONV = 'An ordinary convolution filters space and mixes channels at the same time, which needs many weights. This block separates the two jobs: a depthwise convolution filters each channel on its own, then a 1×1 convolution mixes them. It is called inverted because it is wide in the middle and narrow at both ends, the opposite of a bottleneck.'

const invertedResidual: LayerDef = {
  type: 'InvertedResidual', label: 'Inverted residual', category: 'conv',
  description: 'The block of mobile networks. It expands the channels, filters each one separately (cheap), then mixes and compresses them with a 1×1 convolution.',
  params: [
    int('out_channels', 24, 1, 'Number of channels after the final 1×1 convolution. If it equals the input channels and stride is 1, the input is added to the result.'), int('expansion', 6, 1, 'How many times the channels are multiplied before the depthwise filter. More channels give it more patterns to detect; 6 is the usual value.'), int('kernel_size', 3, 1, 'Side of the depthwise filter. It must be odd. A larger filter stays cheap here, because it reads a single channel.'),
    { ...int('stride', 1, 1, '1 keeps H and W; 2 halves them, and the shortcut then disappears because the shapes differ.'), max: 2 }, int('se', 0, 0, 'Adds a small branch that learns how much each channel matters (squeeze-and-excitation). The value divides the input channels to give the size of that branch; 0 removes it.'),
    choice('activation', 'relu6', ['relu6', 'silu'], 'Non-linearity after the expansion and the depthwise filter: relu6 in MobileNetV2, silu in EfficientNet. It has no effect on shapes or parameters.'),
  ],
  compute(input, p, ctx) {
    const kernel = p.kernel_size as number
    if (kernel % 2 === 0) throw new DimensionError('kernel_size must be odd (3, 5 or 7): the same padding is added on both sides, which only keeps the size with an odd filter.')
    const g = new VisionGraph(ctx)
    const source = g.show('x', 'Input', 'input', imageShape(input, 'Inverted residual'))
    const channels = input[1]
    const expanded = channels * (p.expansion as number)
    const stride = p.stride as number
    const out = p.out_channels as number
    const reduction = p.se as number
    const activation = p.activation === 'silu' ? 'SiLU' : 'ReLU6'
    let x = source
    if (expanded !== channels) x = normalizedConv(g, 'expand', '1×1 expand', x, expanded, 1, 1, 1, activation, 'A 1×1 convolution increases the number of channels, so that the next filter has more material to work with.')
    x = normalizedConv(g, 'dw', `${kernel}×${kernel} depthwise`, x, expanded, kernel, stride, expanded, activation, 'A depthwise convolution: one small filter per channel, and no mixing between channels. It needs k² weights per channel, instead of k² × the number of output channels for an ordinary convolution.')
    if (reduction > 0) x = seBranch(g, x, Math.max(1, Math.floor(channels / reduction)), activation)
    const y = normalizedConv(g, 'project', '1×1 project', x, out, 1, 1, 1, undefined, 'A 1×1 convolution mixes the channels that were filtered separately and compresses them. No activation follows, because cutting negative values here would destroy information.')
    const shortcut = channels === out && stride === 1
    const dimensions: ExplainStep[] = [
      {
        label: 'Channels during the depthwise filter (expansion t × input channels)',
        formula: 'C_{mid} = t\\cdot C_{in}',
        substitution: `${n(p.expansion as number)}\\cdot ${n(channels)}`,
        result: n(expanded),
      },
      {
        label: 'Output size (depthwise convolution with padding ⌊k/2⌋)',
        formula: '(H_{out}, W_{out}) = \\left(\\left\\lceil \\frac{H}{s}\\right\\rceil, \\left\\lceil \\frac{W}{s}\\right\\rceil\\right)',
        substitution: `\\left(\\left\\lceil \\frac{${n(input[2])}}{${stride}}\\right\\rceil, \\left\\lceil \\frac{${n(input[3])}}{${stride}}\\right\\rceil\\right)`,
        result: `(${n(Math.ceil(input[2] / stride))}, ${n(Math.ceil(input[3] / stride))})`,
      },
      shapeStep('Shape before and after the block', '(C_{in}, H, W) \\to (C_{out}, H_{out}, W_{out})', input.slice(1), [out, Math.ceil(input[2] / stride), Math.ceil(input[3] / stride)]),
      {
        label: shortcut ? 'Identity shortcut: stride 1 and the channel count is unchanged' : 'No shortcut: the stride or the channel count changes',
        formula: shortcut ? 'y = F(x) + x' : 'y = F(x)',
        result: shortcut ? '\\text{identity}' : '\\text{none}',
      },
    ]
    if (!shortcut) return g.finish('mbconv', 'Inverted residual', y, undefined, dimensions, undefined, MBCONV)
    const sum = g.show('sum', 'Add shortcut', 'residual', y.shape, [y], { formula: 'y=F(x)+x', note: 'Adds the input to the result. This is possible because stride is 1 and the number of channels has not changed.' })
    g.edges.push({ from: source.id, to: sum.id, kind: 'residual' })
    return g.finish('mbconv', 'Inverted residual', sum, undefined, dimensions, undefined, MBCONV)
  },
}

const inception: LayerDef = {
  type: 'Inception', label: 'Inception v1', category: 'conv',
  description: 'Looks at the same image at several scales at once: 1×1, 3×3 and 5×5 filters and a pooling run in parallel, and their channels are placed side by side.',
  params: [
    int('channels_1x1', 64, 1, 'Output channels of the branch with a single 1×1 convolution, which mixes channels without looking at neighbours.'),
    int('reduce_3x3', 96, 1, 'Channels kept by the 1×1 convolution placed before the 3×3 one. Fewer channels make the 3×3 convolution cheaper.'),
    int('channels_3x3', 128, 1, 'Output channels of the 3×3 branch, which detects small patterns.'),
    int('reduce_5x5', 16, 1, 'Channels kept by the 1×1 convolution placed before the large filter. This matters most here, because a 5×5 filter has 25 weights per channel pair.'),
    int('channels_5x5', 32, 1, 'Output channels of the branch with the large filter, which detects wider patterns.'),
    int('pool_projection', 32, 1, 'Output channels of the pooling branch. Pooling keeps all input channels, so a 1×1 convolution reduces them.'),
    bool('torchvision_3x3', false, 'The paper uses a 5×5 filter in the third branch, but the torchvision library uses 3×3. Switch on to match the torchvision parameter counts.'),
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const x = g.show('x', 'Input', 'input', imageShape(input, 'Inception'))
    const branch = (id: string, label: string, f: (block: VisionGraph, input: Tensor) => Tensor, subtitle: string) => {
      const block = new VisionGraph(ctx, `${id}.`)
      const source = block.show('x', 'Input', 'input', x.shape)
      return g.block(id, label, [x], block, f(block, source), subtitle)
    }
    const layer = (b: VisionGraph, id: string, source: Tensor, out: number, kernel: number) =>
      b.activate(`${id}_relu`, convNorm(b, id, id === 'reduce' ? '1×1 reduce' : id === 'project' ? '1×1 projection' : `${kernel}×${kernel} conv`, source, out, kernel), 'ReLU')
    const large = p.torchvision_3x3 ? 3 : 5
    const branches = [
      branch('branch1', '1×1', (b, s) => layer(b, 'conv', s, p.channels_1x1 as number, 1), 'Mixes the channels at each position, without looking at the neighbours.'),
      branch('branch2', '1×1 → 3×3', (b, s) => layer(b, 'conv', layer(b, 'reduce', s, p.reduce_3x3 as number, 1), p.channels_3x3 as number, 3), 'Reduces the channels with a 1×1 convolution, then looks for small patterns with 3×3 filters.'),
      branch('branch3', p.torchvision_3x3 ? '1×1 → 3×3 (5×5 repl.)' : '1×1 → 5×5', (b, s) => layer(b, 'conv', layer(b, 'reduce', s, p.reduce_5x5 as number, 1), p.channels_5x5 as number, large), 'Reduces the channels strongly, then looks for wider patterns. Without the reduction, this branch would be the most expensive one.'),
      branch('branch4', 'Pool → 1×1', (b, s) => layer(b, 'project',
        b.op('pool', '3×3 max pool', 'elementwise', s, 'MaxPool2d', { kernel_size: 3, stride: 1, padding: 1 }), p.pool_projection as number, 1), 'Keeps the strongest value of each 3×3 neighbourhood, then reduces the channels with a 1×1 convolution.'),
    ]
    const output = g.show('out', 'Concatenate channels', 'concat', imageWith(input, branches.reduce((sum, b) => sum + b.shape[1], 0)), branches,
      { formula: 'y=[\\,b_1\\,\\Vert\\,b_2\\,\\Vert\\,b_3\\,\\Vert\\,b_4\\,]', note: 'Places the channels of the four branches side by side. H and W are identical in all branches, so only the channel counts add up.' })
    return g.finish('inception', 'Inception v1', output, undefined, [
      { label: 'Output channels', formula: 'C_{out}=C_1+C_2+C_3+C_4', substitution: branches.map((b) => n(b.shape[1])).join('+'), result: n(output.shape[1]) },
      { label: 'Spatial size: every branch uses padding ⌊k/2⌋ and stride 1', formula: '(H_{out}, W_{out}) = (H, W)', result: `(${n(input[2])}, ${n(input[3])})` },
      shapeStep('Shape before and after the block', '(C_{in}, H, W) \\to (C_{out}, H, W)', input.slice(1), output.shape.slice(1)),
      ...(p.torchvision_3x3
        ? [{ label: 'Torchvision replaces the 5×5 kernel of branch 3 by a 3×3 kernel', formula: '5{\\times}5 \\to 3{\\times}3', result: `${n(p.channels_5x5 as number)}\\ \\text{channels}` }]
        : []),
    ], undefined, 'The right filter size depends on the size of the object. Instead of choosing, this block runs four branches with different sizes on the same input and lets the next layer use whichever helps. The 1×1 convolutions reduce the channels before the large filters, which keeps the cost low.')
  },
}

export const visionBlocks = [residualDef(false), residualDef(true), invertedResidual, inception]
