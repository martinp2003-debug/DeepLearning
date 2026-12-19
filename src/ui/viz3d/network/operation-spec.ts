import type { LayerInstance, LayerResult, ParamValue } from '@/engine'

export type Operation =
  | { kind: 'window'; role: 'conv' | 'pooling'; reverse: boolean; size: number[]; span: number[]; label: string }
  | { kind: 'flatten' | 'linear' }

function dimensions(value: ParamValue | undefined, rank: number): number[] | undefined {
  const dims = typeof value === 'number' ? Array<number>(rank).fill(value) : value
  if (!Array.isArray(dims) || dims.length !== rank || !dims.every((n) => Number.isInteger(n) && n > 0)) return
  return dims
}

export function operationFor(layer: LayerResult, committed?: LayerInstance): Operation | undefined {
  if (!layer.input || !layer.output || layer.error) return
  if (layer.type === 'Flatten') return { kind: 'flatten' }
  if (layer.type === 'Linear') return { kind: 'linear' }

  const matching = /^(Conv(?:Transpose)?|MaxPool|AvgPool|AdaptiveAvgPool)([123])d$/.exec(layer.type)
  const upsample = layer.type === 'Upsample'
  if (!matching && !upsample) return

  const family = matching?.[1]
  const role = family?.startsWith('Conv') ? 'conv' : 'pooling'
  const rank = upsample ? 2 : Number(matching?.[2])
  const reverse = upsample || family === 'ConvTranspose'
  const input = layer.input.slice(2)
  const output = layer.output.slice(2)
  if (input.length !== rank || output.length !== rank) return

  const params = committed?.type === layer.type ? committed.params : undefined
  const weights = role === 'conv' ? layer.params.find((p) => p.kind === 'weight' && p.shape.length === rank + 2) : undefined
  const adaptive = family === 'AdaptiveAvgPool'
  const exact = adaptive ? input.map((n, i) => {
    // Sample a central output bin. Adaptive bins can have different integer spans.
    const bins = dimensions(params?.output_size, rank)?.[i] ?? output[i]
    const bin = Math.floor(bins / 2)
    return Math.ceil(((bin + 1) / bins) * n) - Math.floor((bin / bins) * n)
  }) : dimensions(weights?.shape.slice(2), rank) ?? dimensions(params?.[upsample ? 'scale_factor' : 'kernel_size'], rank)
  const [large, small] = reverse ? [output, input] : [input, output]
  const size = exact ?? large.map((n, i) => Math.max(1, Math.ceil(n / small[i])))
  const dilation = dimensions(params?.dilation, rank)
  const span = size.map((n, i) => (n - 1) * (dilation?.[i] ?? 1) + 1)
  const description = adaptive ? 'sample window' : upsample ? 'expansion' : role === 'conv' ? 'kernel' : 'window'
  const label = `${exact ? '' : '≈'}${size.join('×')} ${description}`
  return { kind: 'window', role, reverse, size, span, label }
}
