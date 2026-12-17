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
    { key: 'out_channels', label: 'out_channels', kind: 'int', default: 64, min: 1, help: 'Nombre de filtres (C_out)' },
    { key: 'kernel_size', label: 'kernel_size', kind: 'ints', default: 3, min: 1, help: 'k ou k1,k2' },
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
    description: `Convolution ${dims}D. Entrée (N, C_in, ${spatialNames(dims).join(', ')}).`,
    params: convParams(),
    compute(input: Shape, p: Record<string, ParamValue>): ComputeResult {
      if (input.length !== dims + 2) {
        throw new DimensionError(
          `${type} attend un tenseur de rang ${dims + 2} (N, C, ${spatialNames(dims).join(', ')}), reçu rang ${input.length} ${JSON.stringify(input)}`,
        )
      }
      const [N, Cin, ...spatial] = input
      const Cout = p.out_channels as number
      const g = p.groups as number
      const k = expand(p.kernel_size, dims, 'kernel_size')
      const s = expand(p.stride, dims, 'stride')
      const pad = expand(p.padding, dims, 'padding')
      const dil = expand(p.dilation, dims, 'dilation')
      if (Cin % g !== 0) throw new DimensionError(`in_channels (${Cin}) doit être divisible par groups (${g})`)
      if (Cout % g !== 0) throw new DimensionError(`out_channels (${Cout}) doit être divisible par groups (${g})`)

      const names = spatialNames(dims)
      const out = spatial.map((len, i) => convOutLen(len, k[i], s[i], pad[i], dil[i]))
      out.forEach((o, i) => {
        if (o < 1) {
          throw new DimensionError(
            `${names[i]} de sortie = ${o} < 1 : noyau effectif ${dil[i] * (k[i] - 1) + 1} plus grand que l'entrée paddée ${spatial[i] + 2 * pad[i]}`,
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
              label: 'Sortie',
              formula: `(N, C_{out}, ${names.map((x) => `${x}_{out}`).join(', ')})`,
              result: shapeTex([N, Cout, ...out]),
            },
          ],
        },
        {
          title: 'Paramètres',
          steps: [
            {
              label: 'Poids',
              formula: `C_{out} \\times \\frac{C_{in}}{g} \\times ${k.map((_, i) => `k_{${i + 1}}`).join(' \\times ')}`,
              substitution: `${n(Cout)} \\times \\frac{${n(Cin)}}{${g}} \\times ${prodTex(k)}`,
              result: n(wCount),
            },
            p.bias
              ? { label: 'Biais', formula: 'C_{out}', result: n(Cout) }
              : { label: 'Biais', formula: '\\text{bias=False}', result: '0' },
            {
              label: 'Total',
              formula: '\\text{poids} + \\text{biais}',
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
