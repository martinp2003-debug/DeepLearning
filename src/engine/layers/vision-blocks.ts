import { n } from '../tex'
import { DimensionError, type LayerDef } from '../types'
import { bool, choice, imageShape, imageWith, int, type Tensor, VisionGraph } from './vision-graph'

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
  stride = 1, groups = 1, activation?: string) {
  const child = new VisionGraph(g.ctx, `${g.prefix}${id}.`)
  const x = child.show('x', 'Input', 'input', input.shape)
  const norm = convNorm(child, 'conv', label, x, channels, kernel, stride, groups)
  const y = activation ? child.activate('activation', norm, activation) : norm
  const grouped = groups > 1 && groups !== input.shape[1]
  return g.block(id, label, [input], child, y, undefined, grouped ? {
    channelGroups: groups,
    note: 'Each group reads disjoint input channels and produces its own output channels.',
  } : undefined)
}

function squeezeExcite(g: VisionGraph, input: Tensor, squeezeChannels: number, activation: string) {
  const squeeze = g.op('squeeze', 'Squeeze', 'elementwise', input, 'AdaptiveAvgPool2d', { output_size: 1 },
    { note: 'Average each channel over its spatial positions.' })
  const reduce = g.conv('se_reduce', 'Reduce', squeeze, squeezeChannels, 1)
  const hidden = g.activate('se_act', reduce, activation)
  const expand = g.conv('se_expand', 'Expand', hidden, input.shape[1], 1)
  const gate = g.activate('excite', expand, 'Sigmoid gate')
  return g.show('scale', 'Scale channels', 'elementwise', input.shape, [input, gate], {
    formula: 'y_{n,c,h,w}=x_{n,c,h,w}\\,s_{n,c,1,1}',
  })
}

function seBranch(g: VisionGraph, input: Tensor, channels: number, activation: string) {
  const child = new VisionGraph(g.ctx, `${g.prefix}se.`)
  const x = child.show('x', 'Feature map', 'input', input.shape)
  const y = squeezeExcite(child, x, channels, activation)
  return g.block('se', 'Squeeze → excite → scale', [input], child, y)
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
    x = normalizedConv(g, 'conv1', '1×1 reduce', x, width, 1, 1, 1, 'ReLU')
    x = normalizedConv(g, 'conv2', o.groups > 1 ? '3×3 grouped' : '3×3 spatial', x, width, 3, o.stride, o.groups, 'ReLU')
    x = normalizedConv(g, 'conv3', '1×1 expand', x, channels, 1)
  } else {
    x = normalizedConv(g, 'conv1', '3×3 spatial', x, channels, 3, o.stride, 1, 'ReLU')
    x = normalizedConv(g, 'conv2', '3×3 spatial', x, channels, 3)
  }
  if (o.reduction > 0) x = seBranch(g, x, Math.max(1, Math.floor(channels / o.reduction)), 'ReLU')
  const skip = project ? normalizedConv(g, 'shortcut', '1×1 shortcut', input, channels, 1, o.stride) : input
  if (project) g.edges.find((edge) => edge.to === 'shortcut')!.kind = 'residual'
  const add = g.show('sum', 'Add shortcut', 'residual', x.shape, [x], { formula: 'y=F(x)+S(x)' })
  g.edges.push({ from: skip.id, to: add.id, kind: 'residual' })
  return g.activate('out', add, 'ReLU')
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
  return parent.block(id, id.toUpperCase(), [input], g, x, 'ResNet-50 stage')
}

function residualDef(bottleneck: boolean): LayerDef {
  const type = bottleneck ? 'Bottleneck' : 'BasicBlock'
  return {
    type, label: bottleneck ? type : 'Basic block', category: 'conv',
    description: 'Residual block with an optional projection shortcut and squeeze-and-excitation.',
    params: [
      int('planes', 64, 1, bottleneck ? 'Output channels are four times planes.' : 'Output channels.'),
      { ...int('stride', 1), max: 2 },
      ...(bottleneck ? [int('groups', 1), int('width_per_group', 64, 1, 'Base channels per group at planes = 64.')] : []),
      int('se', 0, 0, 'Squeeze-and-excitation reduction ratio. 0 disables SE.'),
      choice('shortcut', 'auto', ['auto', 'projection', 'identity'], 'Auto projects when the main path changes channels or resolution.'),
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
      const dimensions = groups > 1 ? [{ label: 'Cardinality', formula: 'G', result: n(groups) }] : []
      return g.finish(type, bottleneck ? type : 'Basic block', y, undefined, dimensions)
    },
  }
}

const invertedResidual: LayerDef = {
  type: 'InvertedResidual', label: 'Inverted residual', category: 'conv',
  description: 'Expand channels, filter each channel independently, then project. An identity shortcut joins matching shapes.',
  params: [
    int('out_channels', 24), int('expansion', 6, 1, 'Multiplier from input channels to depthwise channels.'), int('kernel_size', 3),
    { ...int('stride', 1), max: 2 }, int('se', 0, 0, 'Reduction on input channels. 0 disables SE.'),
    choice('activation', 'relu6', ['relu6', 'silu']),
  ],
  compute(input, p, ctx) {
    const kernel = p.kernel_size as number
    if (kernel % 2 === 0) throw new DimensionError('The depthwise kernel_size must be odd for symmetric padding.')
    const g = new VisionGraph(ctx)
    const source = g.show('x', 'Input', 'input', imageShape(input, 'Inverted residual'))
    const channels = input[1]
    const expanded = channels * (p.expansion as number)
    const stride = p.stride as number
    const out = p.out_channels as number
    const reduction = p.se as number
    const activation = p.activation === 'silu' ? 'SiLU' : 'ReLU6'
    let x = source
    if (expanded !== channels) x = normalizedConv(g, 'expand', '1×1 expand', x, expanded, 1, 1, 1, activation)
    x = normalizedConv(g, 'dw', `${kernel}×${kernel} depthwise`, x, expanded, kernel, stride, expanded, activation)
    if (reduction > 0) x = seBranch(g, x, Math.max(1, Math.floor(channels / reduction)), activation)
    const y = normalizedConv(g, 'project', '1×1 project', x, out, 1)
    if (channels !== out || stride !== 1) return g.finish('mbconv', 'Inverted residual', y)
    const sum = g.show('sum', 'Add shortcut', 'residual', y.shape, [y], { formula: 'y=F(x)+x' })
    g.edges.push({ from: source.id, to: sum.id, kind: 'residual' })
    return g.finish('mbconv', 'Inverted residual', sum)
  },
}

const inception: LayerDef = {
  type: 'Inception', label: 'Inception v1', category: 'conv',
  description: 'Four parallel paths concatenate on the channel axis.',
  params: [
    int('channels_1x1', 64, 1, 'Output channels of the direct 1×1 branch.'),
    int('reduce_3x3', 96, 1, 'Channels after the 1×1 reduction in the 3×3 branch.'),
    int('channels_3x3', 128, 1, 'Output channels of the 3×3 branch.'),
    int('reduce_5x5', 16, 1, 'Channels after the 1×1 reduction in the large-kernel branch.'),
    int('channels_5x5', 32, 1, 'Output channels of the large-kernel branch.'),
    int('pool_projection', 32, 1, 'Output channels of the 1×1 projection after max pooling.'),
    bool('torchvision_3x3', false, 'Use a 3×3 kernel in the original 5×5 branch, matching torchvision.'),
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const x = g.show('x', 'Input', 'input', imageShape(input, 'Inception'))
    const branch = (id: string, label: string, f: (block: VisionGraph, input: Tensor) => Tensor) => {
      const block = new VisionGraph(ctx, `${id}.`)
      const source = block.show('x', 'Input', 'input', x.shape)
      return g.block(id, label, [x], block, f(block, source))
    }
    const layer = (b: VisionGraph, id: string, source: Tensor, out: number, kernel: number) =>
      b.activate(`${id}_relu`, convNorm(b, id, `${kernel}×${kernel} conv`, source, out, kernel), 'ReLU')
    const large = p.torchvision_3x3 ? 3 : 5
    const branches = [
      branch('branch1', '1×1', (b, s) => layer(b, 'conv', s, p.channels_1x1 as number, 1)),
      branch('branch2', '1×1 → 3×3', (b, s) => layer(b, 'conv', layer(b, 'reduce', s, p.reduce_3x3 as number, 1), p.channels_3x3 as number, 3)),
      branch('branch3', `1×1 → ${large}×${large}`, (b, s) => layer(b, 'conv', layer(b, 'reduce', s, p.reduce_5x5 as number, 1), p.channels_5x5 as number, large)),
      branch('branch4', 'Pool → 1×1', (b, s) => layer(b, 'project',
        b.op('pool', '3×3 max pool', 'elementwise', s, 'MaxPool2d', { kernel_size: 3, stride: 1, padding: 1 }), p.pool_projection as number, 1)),
    ]
    const output = g.show('out', 'Concatenate channels', 'concat', imageWith(input, branches.reduce((sum, b) => sum + b.shape[1], 0)), branches)
    return g.finish('inception', 'Inception v1', output, undefined,
      [{ label: 'Output channels', formula: 'C_{out}=C_1+C_2+C_3+C_4', substitution: branches.map((b) => n(b.shape[1])).join('+'), result: n(output.shape[1]) }])
  },
}

export const visionBlocks = [residualDef(false), residualDef(true), invertedResidual, inception]
