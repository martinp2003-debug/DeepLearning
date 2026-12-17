/**
 * Conv1d / Conv2d / Conv3d — reference implementation of a LayerDef.
 *
 * PyTorch: https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
 *   L_out = floor((L_in + 2·padding − dilation·(kernel − 1) − 1) / stride + 1)
 *   weight: (C_out, C_in / groups, *kernel), bias: (C_out)
 * Keras Conv2D counts the same parameters (kernel_h·kernel_w·C_in/groups·filters + filters).
 */
import { expand, group, n, prodTex, product, shapeTex } from '../tex'
import {
  DimensionError,
  type ComputeResult,
  type ExplainSection,
  type LayerDef,
  type ParamDef,
  type ParamValue,
  type Shape,
} from '../types'

export function spatialNames(dims: number): string[] {
  if (dims === 1) return ['L']
  if (dims === 2) return ['H', 'W']
  return ['D', 'H', 'W']
}

export function convParams(): ParamDef[] {
  return [
    { key: 'out_channels', label: 'out_channels', kind: 'int', default: 64, min: 1, help: 'Number of filters (C_out)' },
    { key: 'kernel_size', label: 'kernel_size', kind: 'ints', default: 3, min: 1, help: 'k, or one value per dimension: k1,k2' },
    { key: 'stride', label: 'stride', kind: 'ints', default: 1, min: 1 },
    { key: 'padding', label: 'padding', kind: 'ints', default: 0, min: 0 },
    { key: 'dilation', label: 'dilation', kind: 'ints', default: 1, min: 1 },
    { key: 'groups', label: 'groups', kind: 'int', default: 1, min: 1 },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ]
}

/** Output length of one spatial dim for a convolution / pooling window. */
export function convOutLen(len: number, k: number, s: number, p: number, d: number, ceil = false): number {
  const num = len + 2 * p - d * (k - 1) - 1
  return (ceil ? Math.ceil(num / s) : Math.floor(num / s)) + 1
}

function makeConv(dims: 1 | 2 | 3): LayerDef {
  const type = `Conv${dims}d`
  return {
    type,
    label: `Conv${dims}D`,
    category: 'conv',
    description: `${dims}D convolution. Input (N, C_in, ${spatialNames(dims).join(', ')}).`,
    params: convParams(),
    compute(input: Shape, p: Record<string, ParamValue>): ComputeResult {
      if (input.length !== dims + 2) {
        throw new DimensionError(
          `${type} expects a rank-${dims + 2} tensor (N, C, ${spatialNames(dims).join(', ')}), got rank ${input.length} ${JSON.stringify(input)}`,
        )
      }
      const [N, Cin, ...spatial] = input
      const Cout = p.out_channels as number
      const g = p.groups as number
      const k = expand(p.kernel_size, dims, 'kernel_size')
      const s = expand(p.stride, dims, 'stride')
      const pad = expand(p.padding, dims, 'padding')
      const dil = expand(p.dilation, dims, 'dilation')
      if (Cin % g !== 0) throw new DimensionError(`in_channels (${Cin}) must be divisible by groups (${g})`)
      if (Cout % g !== 0) throw new DimensionError(`out_channels (${Cout}) must be divisible by groups (${g})`)

      const names = spatialNames(dims)
      const out = spatial.map((len, i) => convOutLen(len, k[i], s[i], pad[i], dil[i]))
      out.forEach((o, i) => {
        if (o < 1) {
          throw new DimensionError(
            `${names[i]} output = ${o} < 1: effective kernel ${dil[i] * (k[i] - 1) + 1} is larger than padded input ${spatial[i] + 2 * pad[i]}`,
          )
        }
      })

      const wShape = [Cout, Cin / g, ...k]
      const params = [group('weight', 'weight', wShape)]
      if (p.bias) params.push(group('bias', 'bias', [Cout]))

      const dimSteps = spatial.map((len, i) => {
        const nm = names[i]
        const num = len + 2 * pad[i] - dil[i] * (k[i] - 1) - 1
        return {
          label: `${nm}_{out}`,
          formula: `${nm}_{out} = \\left\\lfloor \\frac{${nm}_{in} + 2p - d\\,(k - 1) - 1}{s} \\right\\rfloor + 1`,
          substitution: `\\left\\lfloor \\frac{${n(len)} + 2 \\cdot ${pad[i]} - ${dil[i]}\\,(${k[i]} - 1) - 1}{${s[i]}} \\right\\rfloor + 1 = \\left\\lfloor \\frac{${n(num)}}{${s[i]}} \\right\\rfloor + 1`,
          result: n(out[i]),
        }
      })

      const wCount = product(wShape)
      const explain: ExplainSection[] = [
        {
          title: 'Dimensions',
          steps: [
            ...dimSteps,
            {
              label: 'Output',
              formula: `(N, C_{out}, ${names.map((x) => `${x}_{out}`).join(', ')})`,
              result: shapeTex([N, Cout, ...out]),
            },
          ],
        },
        {
          title: 'Parameters',
          steps: [
            {
              label: 'Weights',
              formula: `C_{out} \\times \\frac{C_{in}}{g} \\times ${k.map((_, i) => `k_{${i + 1}}`).join(' \\times ')}`,
              substitution: `${n(Cout)} \\times \\frac{${n(Cin)}}{${g}} \\times ${prodTex(k)}`,
              result: n(wCount),
            },
            p.bias
              ? { label: 'Bias', formula: 'C_{out}', result: n(Cout) }
              : { label: 'Bias', formula: '\\text{bias=False}', result: '0' },
            {
              label: 'Total',
              formula: '\\text{weights} + \\text{bias}',
              substitution: `${n(wCount)} + ${p.bias ? n(Cout) : 0}`,
              result: n(wCount + (p.bias ? Cout : 0)),
            },
          ],
        },
      ]
      return { output: [N, Cout, ...out], params, explain }
    },
  }
}

export const convLayers: LayerDef[] = [makeConv(1), makeConv(2), makeConv(3)]

/**
 * ConvTranspose2d (a.k.a. "deconvolution", Keras Conv2DTranspose).
 * PyTorch: https://pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html
 *   H_out = (H_in − 1)·stride − 2·padding + dilation·(kernel − 1) + output_padding + 1
 *   weight: (C_in, C_out / groups, kH, kW), bias: (C_out)
 * output_padding must be smaller than stride or dilation (PyTorch raises otherwise).
 */
const convTranspose2d: LayerDef = {
  type: 'ConvTranspose2d',
  label: 'ConvTranspose2D',
  category: 'conv',
  description: 'Transposed 2D convolution (learned upsampling). Input (N, C_in, H, W).',
  params: [
    ...convParams().slice(0, 4),
    { key: 'output_padding', label: 'output_padding', kind: 'ints', default: 0, min: 0, help: 'Resolves output-size ambiguity; must be < max(stride, dilation)' },
    ...convParams().slice(4),
  ],
  compute(input: Shape, p: Record<string, ParamValue>): ComputeResult {
    if (input.length !== 4) {
      throw new DimensionError(
        `ConvTranspose2d expects a rank-4 tensor (N, C, H, W), got rank ${input.length} ${JSON.stringify(input)}`,
      )
    }
    const [N, Cin, ...spatial] = input
    const Cout = p.out_channels as number
    const g = p.groups as number
    const k = expand(p.kernel_size, 2, 'kernel_size')
    const s = expand(p.stride, 2, 'stride')
    const pad = expand(p.padding, 2, 'padding')
    const dil = expand(p.dilation, 2, 'dilation')
    const op = expand(p.output_padding, 2, 'output_padding')
    if (Cin % g !== 0) throw new DimensionError(`in_channels (${Cin}) must be divisible by groups (${g})`)
    if (Cout % g !== 0) throw new DimensionError(`out_channels (${Cout}) must be divisible by groups (${g})`)
    const names = spatialNames(2)
    op.forEach((o, i) => {
      if (o >= Math.max(s[i], dil[i])) {
        throw new DimensionError(
          `output_padding (${o}) must be strictly less than max(stride, dilation) = ${Math.max(s[i], dil[i])} (dimension ${names[i]})`,
        )
      }
    })
    const out = spatial.map((len, i) => (len - 1) * s[i] - 2 * pad[i] + dil[i] * (k[i] - 1) + op[i] + 1)
    out.forEach((o, i) => {
      if (o < 1) throw new DimensionError(`${names[i]} output = ${o} < 1: padding (${pad[i]}) is too large`)
    })

    const wShape = [Cin, Cout / g, ...k]
    const params = [group('weight', 'weight', wShape)]
    if (p.bias) params.push(group('bias', 'bias', [Cout]))
    const wCount = product(wShape)

    const dimSteps = spatial.map((len, i) => {
      const nm = names[i]
      return {
        label: `${nm}_{out}`,
        formula: `${nm}_{out} = (${nm}_{in} - 1)\\,s - 2p + d\\,(k - 1) + p_{out} + 1`,
        substitution: `(${n(len)} - 1) \\cdot ${s[i]} - 2 \\cdot ${pad[i]} + ${dil[i]}\\,(${k[i]} - 1) + ${op[i]} + 1`,
        result: n(out[i]),
      }
    })
    const explain: ExplainSection[] = [
      {
        title: 'Dimensions',
        steps: [
          ...dimSteps,
          { label: 'Output', formula: '(N, C_{out}, H_{out}, W_{out})', result: shapeTex([N, Cout, ...out]) },
        ],
      },
      {
        title: 'Parameters',
        steps: [
          {
            label: 'Weights',
            formula: 'C_{in} \\times \\frac{C_{out}}{g} \\times k_1 \\times k_2',
            substitution: `${n(Cin)} \\times \\frac{${n(Cout)}}{${g}} \\times ${prodTex(k)}`,
            result: n(wCount),
          },
          p.bias
            ? { label: 'Bias', formula: 'C_{out}', result: n(Cout) }
            : { label: 'Bias', formula: '\\text{bias=False}', result: '0' },
          {
            label: 'Total',
            formula: '\\text{weights} + \\text{bias}',
            substitution: `${n(wCount)} + ${p.bias ? n(Cout) : 0}`,
            result: n(wCount + (p.bias ? Cout : 0)),
          },
        ],
      },
    ]
    return { output: [N, Cout, ...out], params, explain }
  },
}

convLayers.push(convTranspose2d)
