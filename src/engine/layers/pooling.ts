/**
 * MaxPool / AvgPool / AdaptiveAvgPool, 1d / 2d / 3d.
 *
 * PyTorch: https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html
 *   L_out = floor_or_ceil((L_in + 2p − d(k − 1) − 1) / s) + 1
 *   ceil_mode: the last window must start inside the input or the left padding,
 *   otherwise it is dropped:  if (L_out − 1)·s ≥ L_in + p then L_out −= 1.
 *   padding must be at most half of the kernel size (p ≤ ⌊k/2⌋).
 * AvgPool has no dilation (d = 1). Pooling layers have no parameters.
 * Keras equivalents (channels-first) follow the same arithmetic for 'valid' padding.
 */
import { expand, n, shapeTex } from '../tex'
import {
  DimensionError,
  type ComputeResult,
  type ExplainSection,
  type ExplainStep,
  type LayerDef,
  type ParamDef,
  type ParamValue,
  type Shape,
} from '../types'
import { spatialNames } from './conv'

/** Pooling output length plus whether the ceil-mode last-window rule removed one window. */
export function poolOutLen(len: number, k: number, s: number, p: number, d: number, ceil: boolean) {
  const num = len + 2 * p - d * (k - 1) - 1
  let out = (ceil ? Math.ceil(num / s) : Math.floor(num / s)) + 1
  let dropped = false
  if (ceil && (out - 1) * s >= len + p) {
    out -= 1
    dropped = true
  }
  return { out, num, dropped }
}

function rankError(type: string, dims: number, input: Shape): DimensionError {
  return new DimensionError(
    `${type} expects a rank ${dims + 2} (N, C, ${spatialNames(dims).join(', ')}), got rank ${input.length} ${JSON.stringify(input)}`,
  )
}

const noParamsSection: ExplainSection = {
  title: 'Parameters',
  steps: [{ label: 'Trainable parameters', formula: '\\text{none}', result: '0' }],
}

function makePool(kind: 'Max' | 'Avg', dims: 1 | 2 | 3): LayerDef {
  const type = `${kind}Pool${dims}d`
  const isMax = kind === 'Max'
  const params: ParamDef[] = [
    { key: 'kernel_size', label: 'kernel_size', kind: 'ints', default: 2, min: 1, help: 'k, or one value per dimension: k1,k2' },
    { key: 'stride', label: 'stride', kind: 'ints', default: 2, min: 1 },
    { key: 'padding', label: 'padding', kind: 'ints', default: 0, min: 0, help: 'At most ⌊k/2⌋' },
  ]
  if (isMax) params.push({ key: 'dilation', label: 'dilation', kind: 'ints', default: 1, min: 1 })
  params.push({ key: 'ceil_mode', label: 'ceil_mode', kind: 'bool', default: false, help: 'Round the output size up' })
  if (!isMax) params.push({ key: 'count_include_pad', label: 'count_include_pad', kind: 'bool', default: true })

  return {
    type,
    label: `${kind}Pool${dims}D`,
    category: 'conv',
    description: `${isMax ? 'Max' : 'Average'} pooling ${dims}D. Input (N, C, ${spatialNames(dims).join(', ')}).`,
    params,
    compute(input: Shape, p: Record<string, ParamValue>): ComputeResult {
      if (input.length !== dims + 2) throw rankError(type, dims, input)
      const [N, C, ...spatial] = input
      const k = expand(p.kernel_size, dims, 'kernel_size')
      const s = expand(p.stride, dims, 'stride')
      const pad = expand(p.padding, dims, 'padding')
      const dil = isMax ? expand(p.dilation, dims, 'dilation') : Array(dims).fill(1)
      const ceil = p.ceil_mode as boolean
      const names = spatialNames(dims)

      pad.forEach((pp, i) => {
        if (pp > Math.floor(k[i] / 2)) {
          throw new DimensionError(
            `padding (${pp}) must be at most half the kernel size: ⌊k/2⌋ = ${Math.floor(k[i] / 2)} (dimension ${names[i]})`,
          )
        }
      })

      const res = spatial.map((len, i) => poolOutLen(len, k[i], s[i], pad[i], dil[i], ceil))
      res.forEach((r, i) => {
        if (r.out < 1) {
          throw new DimensionError(
            `${names[i]} output = ${r.out} < 1: effective window ${dil[i] * (k[i] - 1) + 1} is larger than the padded input ${spatial[i] + 2 * pad[i]}`,
          )
        }
      })
      const out = res.map((r) => r.out)

      const rnd = ceil ? ['\\left\\lceil', '\\right\\rceil'] : ['\\left\\lfloor', '\\right\\rfloor']
      const dimSteps: ExplainStep[] = []
      spatial.forEach((len, i) => {
        const nm = names[i]
        const r = res[i]
        const rawOut = (ceil ? Math.ceil(r.num / s[i]) : Math.floor(r.num / s[i])) + 1
        dimSteps.push({
          label: `${nm}_{out}`,
          formula: `${nm}_{out} = ${rnd[0]} \\frac{${nm}_{in} + 2p - d\\,(k - 1) - 1}{s} ${rnd[1]} + 1`,
          substitution: `${rnd[0]} \\frac{${n(len)} + 2 \\cdot ${pad[i]} - ${dil[i]}\\,(${k[i]} - 1) - 1}{${s[i]}} ${rnd[1]} + 1 = ${rnd[0]} \\frac{${n(r.num)}}{${s[i]}} ${rnd[1]} + 1`,
          result: n(rawOut),
        })
        if (ceil) {
          dimSteps.push({
            label: `Last window (${nm})`,
            formula: `(${nm}_{out} - 1)\\,s \\ge ${nm}_{in} + p \\;\\Rightarrow\\; ${nm}_{out} \\leftarrow ${nm}_{out} - 1`,
            substitution: `(${n(rawOut)} - 1) \\cdot ${s[i]} = ${n((rawOut - 1) * s[i])} ${r.dropped ? '\\ge' : '<'} ${n(len)} + ${pad[i]} = ${n(len + pad[i])}`,
            result: r.dropped ? `${n(r.out)} \\;(\\text{window dropped})` : `${n(r.out)} \\;(\\text{kept})`,
          })
        }
      })
      dimSteps.push({
        label: 'Output',
        formula: `(N, C, ${names.map((x) => `${x}_{out}`).join(', ')})`,
        result: shapeTex([N, C, ...out]),
      })

      const warnings: string[] = []
      if (!isMax && pad.some((x) => x > 0)) {
        warnings.push(
          p.count_include_pad
            ? 'count_include_pad = True: padding zeros count in the average.'
            : 'count_include_pad = False: only real elements count in the average.',
        )
      }
      return {
        output: [N, C, ...out],
        params: [],
        explain: [{ title: 'Dimensions', steps: dimSteps }, noParamsSection],
        warnings,
      }
    },
  }
}

function makeAdaptive(dims: 1 | 2 | 3): LayerDef {
  const type = `AdaptiveAvgPool${dims}d`
  return {
    type,
    label: `AdaptiveAvgPool${dims}D`,
    category: 'conv',
    description: `Adaptive average pooling ${dims}D: the output size is fixed.`,
    params: [{ key: 'output_size', label: 'output_size', kind: 'ints', default: 1, min: 1, help: 'Spatial output size: o or o1,o2' }],
    compute(input: Shape, p: Record<string, ParamValue>): ComputeResult {
      if (input.length !== dims + 2) throw rankError(type, dims, input)
      const [N, C, ...spatial] = input
      const o = expand(p.output_size, dims, 'output_size')
      const names = spatialNames(dims)
      const steps: ExplainStep[] = spatial.map((len, i) => ({
        label: `${names[i]}_{out}`,
        formula: `${names[i]}_{out} = \\text{output\\_size}`,
        substitution: `${n(len)} \\to ${n(o[i])}`,
        result: n(o[i]),
      }))
      steps.push({
        label: 'Output',
        formula: `(N, C, ${names.map((x) => `${x}_{out}`).join(', ')})`,
        result: shapeTex([N, C, ...o]),
      })
      const warnings: string[] = []
      if (spatial.some((len, i) => o[i] > len)) {
        warnings.push('output_size exceeds the input size: windows overlap / repeat.')
      }
      return { output: [N, C, ...o], params: [], explain: [{ title: 'Dimensions', steps }, noParamsSection], warnings }
    },
  }
}

export const poolingLayers: LayerDef[] = [
  makePool('Max', 1),
  makePool('Max', 2),
  makePool('Max', 3),
  makePool('Avg', 1),
  makePool('Avg', 2),
  makePool('Avg', 3),
  makeAdaptive(1),
  makeAdaptive(2),
  makeAdaptive(3),
]
