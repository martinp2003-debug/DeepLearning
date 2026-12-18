import { type LayerDef, DimensionError, type ExplainStep } from '../../types'
import { int, choice, VisionGraph, imageShape, shapeStep } from '../vision-graph'
import { normalizedConv, seBranch } from './block-ops'
import { n } from '../../tex'

const MBCONV = 'An ordinary convolution filters space and mixes channels at the same time, which needs many weights. This block separates the two jobs: a depthwise convolution filters each channel on its own, then a 1×1 convolution mixes them. It is called inverted because it is wide in the middle and narrow at both ends, the opposite of a bottleneck.'

export const invertedResidual: LayerDef = {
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
