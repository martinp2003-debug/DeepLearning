import { VisionGraph, type Tensor, shapeStep, int, choice, imageShape } from '../vision-graph'
import { DimensionError, type Shape, type ExplainStep, type LayerDef } from '../../types'
import { normalizedConv, seBranch } from './block-ops'
import { n } from '../../tex'

interface ResidualOptions {
  planes: number
  stride: number
  groups: number
  width: number
  reduction: number
  shortcut: string
  bottleneck: boolean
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

export function residualDef(bottleneck: boolean): LayerDef {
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
