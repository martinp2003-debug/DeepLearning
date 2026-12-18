import { DimensionError, type LayerDef } from '../types'
import { imageShape, int, type Tensor, VisionGraph } from './vision-graph'

const unetClassic: LayerDef = {
  type: 'UNetClassic', label: 'U-Net (2015)', category: 'conv',
  description: 'Valid 3×3 convolutions, max pooling, up-convolutions, and cropped skip concatenations.',
  params: [
    { ...int('depth', 4, 1, 'Number of pooling and up-convolution stages.'), max: 6 },
    int('base_channels', 64, 1, 'Channels at the finest resolution. The width doubles after each pool.'),
    int('classes', 2, 1, 'Number of output logits per pixel.'),
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const depth = p.depth as number
    const base = p.base_channels as number
    const channels = Array.from({ length: depth + 1 }, (_, level) => base * 2 ** level)
    const source = g.show('x', 'Input tile', 'input', imageShape(input, 'Classic U-Net'))
    let x = source
    const skips: Tensor[] = []
    const doubleConv = (child: VisionGraph, x: Tensor, channels: number) => {
      const first = child.activate('relu1', child.conv('conv1', 'Valid 3×3 conv', x, channels, 3), 'ReLU')
      return child.activate('relu2', child.conv('conv2', 'Valid 3×3 conv', first, channels, 3), 'ReLU')
    }
    for (let level = 0; level <= depth; level++) {
      const id = `down${level}`
      const child = new VisionGraph(ctx, `${id}.`)
      let step = child.show('x', 'Input', 'input', x.shape)
      if (level > 0) step = child.op('pool', '2×2 max pool', 'elementwise', step, 'MaxPool2d', { kernel_size: 2, stride: 2 })
      const y = doubleConv(child, step, channels[level])
      x = g.block(id, level === depth ? 'Bottleneck' : `Encoder ${level + 1}`, [x], child, y)
      if (level < depth) skips.push(x)
    }
    for (let level = depth - 1; level >= 0; level--) {
      const skip = skips[level]
      const id = `up${level}`
      const child = new VisionGraph(ctx, `${id}.`)
      const incoming = child.show('x', 'Coarse feature map', 'input', x.shape)
      const upsampled = child.op('up', '2×2 up-convolution', 'linear', incoming, 'ConvTranspose2d',
        { out_channels: channels[level], kernel_size: 2, stride: 2 })
      const lateral = child.show('skip', 'Encoder skip', 'input', skip.shape)
      const [batch, , height, width] = upsampled.shape
      const dh = skip.shape[2] - height
      const dw = skip.shape[3] - width
      if (dh < 0 || dw < 0) throw new DimensionError('An encoder skip is smaller than the up-convolution output. Adjust the input size.')
      const crop = child.show('crop', 'Center crop', 'elementwise', [batch, skip.shape[1], height, width], [lateral], {
        note: `Crop starts ${Math.floor(dh / 2)} pixels down and ${Math.floor(dw / 2)} pixels across.`,
      })
      const joined = child.show('concat', 'Concatenate channels', 'concat', [batch, channels[level] + skip.shape[1], height, width], [upsampled, crop])
      const y = doubleConv(child, joined, channels[level])
      x = g.block(id, `Decoder ${level + 1}`, [x], child, y, 'Upsample, crop the matching encoder feature map, then join along channels.')
      g.edges.push({ from: skip.id, to: id, kind: 'residual', label: 'crop + concat' })
    }
    const output = g.conv('logits', '1×1 class logits', x, p.classes as number, 1)
    return g.finish('unet-classic', 'U-Net (2015)', output, undefined, [
      { label: 'Each valid convolution reduces height and width by 2', formula: 'H_{out}=H_{in}-2,\\quad W_{out}=W_{in}-2' },
    ])
  },
}

export const visionSegmentation = [unetClassic]
