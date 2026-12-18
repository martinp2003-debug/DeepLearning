/**
 * Conv1d / Conv2d / Conv3d — reference implementation of a LayerDef.
 *
 * PyTorch: https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
 *   L_out = floor((L_in + 2·padding − dilation·(kernel − 1) − 1) / stride + 1)
 *   weight: (C_out, C_in / groups, *kernel), bias: (C_out)
 * Keras Conv2D counts the same parameters (kernel_h·kernel_w·C_in/groups·filters + filters).
 */
import { expand, group, n, prodTex, product, rankMismatch, shapeTex } from '../tex'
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

/** Way out of a rank error: the sibling layer that fits this tensor (Conv1d → Conv2d), or where to put this one. */
export function rankHint(type: string, dims: number, input: Shape): string {
  const fit = input.length - 2
  const family = type.replace(/\dd$/, '')
  if (fit >= 1 && fit <= 3 && fit !== dims && family !== 'ConvTranspose') return ` Use ${family}${fit}d for this shape.`
  if (input.length === 2) return ` The spatial dimensions are missing: give the input tensor ${dims + 2} dimensions, or place this layer before Flatten.`
  return ''
}

/** The window does not fit in the padded input, so there is no output position at all. */
export function windowTooLarge(dim: string, what: 'kernel' | 'window', len: number, k: number, p: number, d: number): string {
  const span = d * (k - 1) + 1
  const spanTxt = d > 1 ? `covers ${span} (kernel_size ${k}, dilation ${d})` : `is ${k}`
  const lenTxt = p > 0 ? `${len} + 2·${p} = ${len + 2 * p}` : String(len)
  return `The ${what} does not fit: along ${dim} it ${spanTxt}, but the input is only ${lenTxt}. Reduce kernel_size${d > 1 ? ' or dilation' : ''}, or increase padding.`
}

/** Actionable message for `groups`, listing the values that work (few enough to read). */
export function checkGroups(Cin: number, Cout: number, g: number): void {
  const bad = Cin % g !== 0 ? (['in_channels', Cin] as const) : Cout % g !== 0 ? (['out_channels', Cout] as const) : null
  if (!bad) return
  const ok: number[] = []
  for (let d = 1; d <= Math.min(Cin, Cout) && ok.length < 8; d++) if (Cin % d === 0 && Cout % d === 0) ok.push(d)
  const list = ok.length === 1 ? 'groups = 1' : `groups = ${ok.join(', ')}${ok.length === 8 ? '…' : ''}`
  throw new DimensionError(`groups = ${g} must divide ${bad[0]} = ${bad[1]}. Values that work here: ${list}.`)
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
    description: `Slides small learned filters along ${dims === 1 ? 'a sequence' : dims === 2 ? 'an image' : 'a volume or a video'} to detect local patterns wherever they appear. The same weights are reused at every position, so the parameter count does not depend on the input size.`,
    params: convParams(),
    compute(input: Shape, p: Record<string, ParamValue>): ComputeResult {
      if (input.length !== dims + 2) {
        throw new DimensionError(
          rankMismatch(type, String(dims + 2), `(N, C, ${spatialNames(dims).join(', ')})`, input) + rankHint(type, dims, input),
        )
      }
      const [N, Cin, ...spatial] = input
      const Cout = p.out_channels as number
      const g = p.groups as number
      const k = expand(p.kernel_size, dims, 'kernel_size')
      const s = expand(p.stride, dims, 'stride')
      const pad = expand(p.padding, dims, 'padding')
      const dil = expand(p.dilation, dims, 'dilation')
      checkGroups(Cin, Cout, g)

      const names = spatialNames(dims)
      const out = spatial.map((len, i) => convOutLen(len, k[i], s[i], pad[i], dil[i]))
      out.forEach((o, i) => {
        if (o < 1) {
          throw new DimensionError(
            windowTooLarge(names[i], 'kernel', spatial[i], k[i], pad[i], dil[i]),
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
          formula: `\\left\\lfloor \\frac{${nm}_{in} + 2p - d\\,(k - 1) - 1}{s} \\right\\rfloor + 1`,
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
  description: 'Enlarges a feature map with learned filters: each input value paints a k × k patch of the output. A stride of 2 doubles H and W, as in generators and decoders.',
  params: [
    ...convParams().slice(0, 4),
    { key: 'output_padding', label: 'output_padding', kind: 'ints', default: 0, min: 0, help: 'Adds rows and columns on one side of the output. With a stride of 2 or more, several output sizes are possible, and this picks one. It must be smaller than stride or dilation.' },
    ...convParams().slice(4),
  ],
  compute(input: Shape, p: Record<string, ParamValue>): ComputeResult {
    if (input.length !== 4) {
      throw new DimensionError(
        rankMismatch('ConvTranspose2d', '4', '(N, C, H, W)', input) + rankHint('ConvTranspose2d', 2, input),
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
    checkGroups(Cin, Cout, g)
    const names = spatialNames(2)
    op.forEach((o, i) => {
      if (o >= Math.max(s[i], dil[i])) {
        throw new DimensionError(
          `output_padding = ${o} is too large along ${names[i]}: it must be smaller than the larger of stride and dilation, here ${Math.max(s[i], dil[i])}. Lower output_padding or increase stride.`,
        )
      }
    })
    const out = spatial.map((len, i) => (len - 1) * s[i] - 2 * pad[i] + dil[i] * (k[i] - 1) + op[i] + 1)
    out.forEach((o, i) => {
      if (o < 1) throw new DimensionError(`The output would have ${names[i]} = ${o}, but it needs at least 1. In a transposed convolution, padding removes ${pad[i]} rows or columns from each side: reduce padding, or increase kernel_size or stride.`)
    })

    const wShape = [Cin, Cout / g, ...k]
    const params = [group('weight', 'weight', wShape)]
    if (p.bias) params.push(group('bias', 'bias', [Cout]))
    const wCount = product(wShape)

    const dimSteps = spatial.map((len, i) => {
      const nm = names[i]
      return {
        label: `${nm}_{out}`,
        formula: `(${nm}_{in} - 1)\\,s - 2p + d\\,(k - 1) + p_{out} + 1`,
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
