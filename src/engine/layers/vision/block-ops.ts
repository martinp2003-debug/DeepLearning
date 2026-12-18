import { VisionGraph, type Tensor } from '../vision-graph'

export function convNorm(g: VisionGraph, id: string, label: string, x: Tensor, channels: number, kernel: number, stride = 1, groups = 1) {
  const y = g.conv(id, label, x, channels, kernel, stride, Math.floor(kernel / 2), false, groups)
  return g.op(`${id}_bn`, 'Batch norm', 'norm', y, 'BatchNorm2d')
}

export function normalizedConv(g: VisionGraph, id: string, label: string, input: Tensor, channels: number, kernel: number,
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

export function seBranch(g: VisionGraph, input: Tensor, channels: number, activation: string) {
  const child = new VisionGraph(g.ctx, `${g.prefix}se.`)
  const x = child.show('x', 'Feature map', 'input', input.shape)
  const y = squeezeExcite(child, x, channels, activation)
  return g.block('se', 'Squeeze → excite → scale', [input], child, y, 'This branch lets the network choose which channels matter for the current image. It averages each channel (squeeze), computes one gate per channel from these averages (excite), then multiplies the channels by their gates (scale).')
}
