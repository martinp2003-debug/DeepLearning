import type { LayerDef } from '../../types'
import { int, bool, VisionGraph, imageShape, type Tensor, imageWith, shapeStep } from '../vision-graph'
import { convNorm } from './block-ops'
import { n } from '../../tex'

export const inception: LayerDef = {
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
