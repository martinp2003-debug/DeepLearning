import { n } from '../tex'
import { DimensionError, type ExplainStep, type LayerDef } from '../types'
import { imageShape, int, shapeStep, type Tensor, VisionGraph } from './vision-graph'

const unetClassic: LayerDef = {
  type: 'UNetClassic', label: 'U-Net (2015)', category: 'conv',
  description: 'Gives a class to every pixel of an image (2015 version, designed for microscopy). It shrinks the image to understand it, then enlarges it again, reusing the fine details saved on the way down.',
  params: [
    { ...int('depth', 4, 1, 'How many times the image is halved, then doubled again. A deeper network sees a wider area but needs a larger input.'), max: 6 },
    int('base_channels', 64, 1, 'Number of channels at full resolution. It doubles each time the image is halved.'),
    int('classes', 2, 1, 'Number of classes, so the number of scores predicted for each pixel.'),
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const depth = p.depth as number
    const base = p.base_channels as number
    const channels = Array.from({ length: depth + 1 }, (_, level) => base * 2 ** level)
    const source = g.show('x', 'Input tile', 'input', imageShape(input, 'Classic U-Net'), [], { note: 'A piece (tile) of a larger image. The output is smaller than the input, so a large image is processed as overlapping tiles.' })
    let x = source
    const skips: Tensor[] = []
    const offsets: string[] = []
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
      x = g.block(id, level === depth ? 'Bottleneck' : `Encoder ${level + 1}`, [x], child, y, level === depth ? 'The lowest resolution, where each position sees the widest area. This is where the network knows best what it is looking at, and least precisely where.' : `${level > 0 ? 'Halves the image with max pooling, then' : 'Looks for patterns with'} ${level > 0 ? 'looks for patterns with ' : ''}two 3×3 convolutions. The result goes down and is also saved for the matching decoder level.`)
      if (level < depth) skips.push(x)
    }
    for (let level = depth - 1; level >= 0; level--) {
      const skip = skips[level]
      const id = `up${level}`
      const child = new VisionGraph(ctx, `${id}.`)
      const incoming = child.show('x', 'Coarse feature map', 'input', x.shape)
      const upsampled = child.op('up', '2×2 up-convolution', 'linear', incoming, 'ConvTranspose2d',
        { out_channels: channels[level], kernel_size: 2, stride: 2 }, { note: 'Doubles H and W with learned filters and halves the number of channels.' })
      const lateral = child.show('skip', 'Encoder skip', 'input', skip.shape, [], { note: 'The features saved by the encoder at this resolution. They still contain the precise outlines.' })
      const [batch, , height, width] = upsampled.shape
      const dh = skip.shape[2] - height
      const dw = skip.shape[3] - width
      if (dh < 0 || dw < 0) throw new DimensionError('An encoder skip is smaller than the up-convolution output. Adjust the input size.')
      offsets.push(`(${Math.floor(dh / 2)}, ${Math.floor(dw / 2)})`)
      const crop = child.show('crop', 'Center crop', 'elementwise', [batch, skip.shape[1], height, width], [lateral], {
        note: `The saved map is larger than the current one, because the convolutions without padding trim the borders. Only its centre is kept: ${Math.floor(dh / 2)} pixels are removed at the top and ${Math.floor(dw / 2)} on the left.`,
      })
      const joined = child.show('concat', 'Concatenate channels', 'concat', [batch, channels[level] + skip.shape[1], height, width], [upsampled, crop], { note: 'Places the two sets of channels side by side: the decoder brings what was recognized, the encoder brings where the edges are.' })
      const y = doubleConv(child, joined, channels[level])
      x = g.block(id, `Decoder ${level + 1}`, [x], child, y, 'Doubles the size of the image, joins the matching encoder features, then merges the two with 3×3 convolutions.')
      g.edges.push({ from: skip.id, to: id, kind: 'residual', label: 'crop + concat' })
    }
    const output = g.conv('logits', '1×1 class logits', x, p.classes as number, 1, 1, 0, true, 1, { note: 'A 1×1 convolution acts as a small classifier at each pixel: it turns the features into one score per class.' })
    const heights = (prefix: string) => g.nodes.filter((node) => node.id.startsWith(prefix)).map((node) => n(node.shapes[0][2]))
    const encoder = heights('down')
    const decoder = heights('up')
    const dimensions: ExplainStep[] = [
      { label: 'A 3×3 convolution without padding (called valid) cannot be centred on the border pixels, so H and W lose 2', formula: 'H_{out}=H_{in}-2,\\quad W_{out}=W_{in}-2' },
      { label: `Channels at the bottleneck (width doubles after each of the ${depth} pools)`, formula: 'C_{\\text{bottom}} = c_0\\,2^{D}', substitution: `${n(base)}\\cdot 2^{${depth}}`, result: n(channels[depth]) },
      { label: 'Encoder height after each level (two valid 3×3 convolutions; 2×2 pool before levels 1 and up)', formula: 'H_0 = H_{in}-4,\\quad H_{l+1} = \\lfloor H_l / 2 \\rfloor - 4', substitution: encoder.join(' \\to '), result: n(g.nodes.find((node) => node.id === `down${depth}`)!.shapes[0][2]) },
      ...(depth > 0 ? [
        { label: 'Decoder height after each level (2×2 up-convolution doubles, then two valid 3×3 convolutions)', formula: 'H_{\\text{new}} = 2H - 4', substitution: decoder.join(' \\to '), result: decoder[decoder.length - 1] },
        { label: 'Center-crop offset (rows, cols) of each skip, deepest level first', formula: '\\left\\lfloor \\frac{H_{\\text{skip}} - H_{\\text{up}}}{2} \\right\\rfloor', result: offsets.join(',\\ ') },
      ] : []),
      shapeStep('From the input tile to one score per class and per pixel (K classes)', '(C_{in}, H, W) \\to (K, H_{out}, W_{out})', input.slice(1), output.shape.slice(1)),
    ]
    const stages: ExplainStep[] = [
      { label: 'Two 3×3 convolutions of level l (with bias)', formula: '9\\,C_{\\text{in}}C_l + C_l + 9\\,C_l^{2} + C_l' },
      { label: '2×2 up-convolution to level l (with bias)', formula: '4\\,C_{l+1}C_l + C_l' },
      ...g.breakdown(false),
    ]
    return g.finish('unet-classic', 'U-Net (2015)', output, undefined, dimensions, stages, 'To label a pixel, the network must know what the object is (a wide view) and exactly where it ends (fine detail). The left side of the U shrinks the image to widen the view; the right side enlarges it again. The horizontal links bring back the details saved on the way down. The convolutions use no padding, so the output is smaller than the input.')
  },
}

export const visionSegmentation = [unetClassic]
