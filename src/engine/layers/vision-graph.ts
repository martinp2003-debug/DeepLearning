import { node, whole } from '../internals'
import { parseParams } from '../params'
import { getLayerDef } from '../registry'
import { n, shapeTex } from '../tex'
import { DimensionError, type ComputeContext, type ComputeResult, type ExplainStep, type InternalEdge, type InternalGraph, type InternalNode, type ParamDef, type ParamGroup, type ParamValue, type Shape } from '../types'

export const int = (key: string, value: number, min = 1, help?: string): ParamDef =>
  ({ key, label: key, kind: 'int', default: value, min, help })
export const bool = (key: string, value: boolean, help?: string): ParamDef =>
  ({ key, label: key, kind: 'bool', default: value, help })
export const choice = (key: string, value: string, options: string[], help?: string): ParamDef =>
  ({ key, label: key, kind: 'enum', default: value, options, help })

export interface Tensor {
  id: string
  shape: Shape
}

type Values = Record<string, ParamValue>
type Output = [label: string, tensor: Tensor]

export function imageShape(input: Shape, label: string) {
  if (input.length !== 4) throw new DimensionError(`${label} expects (N, C, H, W).`)
  return input
}

export const imageWith = ([batch, , height, width]: Shape, channels: number) => [batch, channels, height, width]
export const halfImage = ([batch, channels, height, width]: Shape) => [batch, channels, Math.ceil(height / 2), Math.ceil(width / 2)]

/** One line of a parameter breakdown: a primitive (Conv, BatchNorm…) or a block summing its children. */
export interface LedgerEntry {
  label: string
  /** Trainable weights and biases of this entry (buffers excluded, like the table). */
  count: number
  formula?: string
  substitution?: string
  children: LedgerEntry[]
}

const trainableCount = (groups: ParamGroup[]) => groups.filter((g) => g.kind !== 'buffer').reduce((total, g) => total + g.count, 0)

/** Symbolic parameter count of a primitive and its numeric application, read from the real tensor shapes. */
function leafEntry(type: string, label: string, groups: ParamGroup[], input: Shape): LedgerEntry {
  const weight = groups.find((g) => g.name.endsWith('weight'))
  const bias = groups.find((g) => g.name.endsWith('bias'))
  const count = trainableCount(groups)
  const base = { label, count, children: [] as LedgerEntry[] }
  if (type === 'Conv2d' && weight) {
    const [co, cg, kh, kw] = weight.shape
    const grouped = input[1] !== cg
    return {
      ...base,
      formula: `C_{out}${grouped ? '\\,\\frac{C_{in}}{g}' : '\\,C_{in}'}\\,k_h k_w${bias ? ' + C_{out}' : ''}`,
      substitution: `${n(co)}\\cdot${grouped ? `\\frac{${n(input[1])}}{${n(input[1] / cg)}}` : n(cg)}\\cdot${kh}\\cdot${kw}${bias ? ` + ${n(co)}` : ''}`,
    }
  }
  if (type === 'ConvTranspose2d' && weight) {
    const [ci, cg, kh, kw] = weight.shape
    return { ...base, formula: `C_{in}\\,\\frac{C_{out}}{g}\\,k_h k_w${bias ? ' + C_{out}' : ''}`, substitution: `${n(ci)}\\cdot${n(cg)}\\cdot${kh}\\cdot${kw}${bias ? ` + ${n(bias.count)}` : ''}` }
  }
  if (type === 'BatchNorm2d' && weight) {
    return { ...base, label: `${label} (γ, β)`, formula: '2C', substitution: `2\\cdot${n(weight.count)}` }
  }
  if (type === 'Linear' && weight) {
    const [out, features] = weight.shape
    return { ...base, formula: `F\\cdot\\text{out}${bias ? ' + \\text{out}' : ''}`, substitution: `${n(features)}\\cdot${n(out)}${bias ? ` + ${n(out)}` : ''}` }
  }
  return { ...base, formula: '\\sum \\text{tensors}', substitution: groups.filter((g) => g.kind !== 'buffer').map((g) => n(g.count)).join(' + ') }
}

const SYMBOLS: Record<string, string> = { Conv2d: 'conv', ConvTranspose2d: 'up', BatchNorm2d: 'BN', Linear: 'FC' }

/** A block's parameters are the sum of its children, named by kind when each kind appears once. */
function blockEntry(label: string, children: LedgerEntry[], types: string[]): LedgerEntry {
  const kept = children.filter((c) => c.count > 0)
  const names = types.map((t) => SYMBOLS[t])
  const unique = names.length === kept.length && names.every((x) => x) && new Set(names).size === names.length
  return {
    label,
    count: kept.reduce((total, c) => total + c.count, 0),
    formula: unique ? names.map((x) => `P_{\\text{${x}}}`).join(' + ') : '\\sum_i P_i',
    substitution: kept.map((c) => n(c.count)).join(' + '),
    children: kept,
  }
}

/** Breakdown steps: one per entry, plus its direct children when the layer is small enough to read. */
export function ledgerSteps(entries: LedgerEntry[], expand = entries.length <= 6): ExplainStep[] {
  const step = (e: LedgerEntry, prefix: string, parent?: LedgerEntry): ExplainStep => ({ label: `${prefix}${parent && parent.label === e.label ? 'convolution' : e.label}`, formula: e.formula, substitution: e.substitution, result: n(e.count) })
  return entries.filter((e) => e.count > 0).flatMap((e) => [step(e, ''), ...(expand ? e.children.map((c) => step(c, '↳ ', e)) : [])])
}

/** `(C, H, W) → (C', H', W')` as formula + substitution + result. */
export const shapeStep = (label: string, formula: string, from: Shape, to: Shape): ExplainStep =>
  ({ label, formula, substitution: `${shapeTex(from)} \\to`, result: shapeTex(to) })

/** Default explanation of an activation node, by label. */
const NOTES: Record<string, string> = {
  ReLU: 'Keeps positive values and replaces negative ones by 0. Without a non-linearity, stacked layers would be equivalent to a single one.',
  ReLU6: 'A ReLU that also cuts values above 6. The bounded range survives the low-precision arithmetic of phones.',
  SiLU: 'A smooth version of ReLU: large positive values pass, negative values are mostly removed.',
  'Leaky ReLU': 'A ReLU that multiplies negative values by a small slope instead of cutting them to 0, so gradients keep flowing.',
  'Sigmoid gate': 'Squeezes each value between 0 and 1, so it can be used as a gate: 0 blocks, 1 lets everything pass.',
}

/** Default explanation of a primitive layer, by type. */
const OP_NOTES: Record<string, string> = {
  Conv2d: 'Slides learned filters over the image. Each output channel shows where one pattern was found.',
  ConvTranspose2d: 'Enlarges the feature map with learned filters: each input value paints a small patch of the output.',
  BatchNorm2d: 'Rescales each channel to mean 0 and variance 1 over the batch, then applies a learned scale and shift. This makes training faster and more stable.',
  Linear: 'Every output is a weighted sum of all the input features.',
  MaxPool2d: 'Keeps the strongest value of each window, which shrinks the map without any parameter.',
  AdaptiveAvgPool2d: 'Averages each channel over its positions.',
  Flatten: 'Lines up all the values of an image in one vector, so a linear layer can read them.',
  Dropout: 'Sets a random part of the values to 0 during training, so the network does not rely on any single one. It does nothing at inference.',
}

const ACTIVATIONS: Record<string, string> = {
  'ReLU': '\\max(0, x)', 'ReLU6': '\\min(6, \\max(0, x))', 'SiLU': 'x\\,\\sigma(x)', 'Sigmoid gate': '\\sigma(x)', 'Leaky ReLU': '\\max(0, x) + \\alpha\\min(0, x)',
}

const windowOut = (label: string, h: number, ho: number, k: number, s: number, pad: number) =>
  `${label}_{out}=\\left\\lfloor\\frac{${n(h)} + 2\\cdot${pad} - ${k}}{${s}}\\right\\rfloor + 1 = ${n(ho)}`

/** Compact equation shown when a node is clicked in the Inside view. */
function opFormula(type: string, input: Shape, output: Shape, values: Values): string | undefined {
  const k = Array.isArray(values.kernel_size) ? values.kernel_size[0] : (values.kernel_size as number | undefined)
  const s = (values.stride as number | undefined) ?? 1
  const pad = (values.padding as number | undefined) ?? 0
  switch (type) {
    case 'Conv2d': return `y = W \\ast x${values.bias === false ? '' : ' + b'},\\quad ${windowOut('H', input[2], output[2], k ?? 1, s, pad)}`
    case 'ConvTranspose2d': return `H_{out}=(H-1)\\,s + k = (${n(input[2])}-1)\\cdot${s} + ${k ?? 1} = ${n(output[2])}`
    case 'BatchNorm2d': return 'y=\\gamma\\,\\frac{x-\\mu}{\\sqrt{\\sigma^2+\\varepsilon}}+\\beta'
    case 'Linear': return 'y = xW^{\\top} + b'
    case 'MaxPool2d': return `y=\\max_{\\text{window}} x,\\quad ${windowOut('H', input[2], output[2], k ?? 1, s, pad)}`
    case 'AdaptiveAvgPool2d': return 'y_c=\\frac{1}{HW}\\sum_{h,w}x_{c,h,w}'
    case 'Flatten': return `(N, \\dots) \\to (N, \\prod)`
    case 'Dropout': return 'y=\\frac{m\\odot x}{1-p}'
  }
}

export function parameterSteps(stages: [string, ParamGroup[]][]): ExplainStep[] {
  return stages.map(([label, params]) => ({
    label,
    result: n(params.filter((p) => p.kind !== 'buffer').reduce((total, p) => total + p.count, 0)),
  }))
}

/** Builds the calculation and its diagram together. A primitive owns the same groups it returns. */
export class VisionGraph {
  readonly nodes: InternalNode[] = []
  readonly edges: InternalEdge[] = []
  readonly params: ParamGroup[] = []
  readonly ledger: LedgerEntry[] = []
  private readonly kinds = new Map<LedgerEntry, string>()

  constructor(readonly ctx: ComputeContext, readonly prefix = '') {}

  show(id: string, label: string, kind: InternalNode['kind'], shape: Shape, from: Tensor[] = [], extra: Partial<InternalNode> = {}): Tensor {
    this.nodes.push(node(id, label, kind, [shape], [], undefined, NOTES[label] ?? (kind === 'input' ? 'The feature map that enters this diagram.' : undefined), extra))
    this.edges.push(...from.map((source) => ({ from: source.id, to: id })))
    return { id, shape }
  }

  op(id: string, label: string, kind: InternalNode['kind'], from: Tensor, type: string, values: Values = {}, extra?: Partial<InternalNode>): Tensor {
    const definition = getLayerDef(type)
    if (!definition) throw new Error(`Vision primitive ${type} is missing.`)
    const { params, errors } = parseParams(definition, values)
    const error = Object.values(errors)[0]
    if (error) throw new DimensionError(error)
    const result = definition.compute(from.shape, params, this.ctx)
    const groups = result.params.map((group) => ({ ...group, name: `${this.prefix}${id}.${group.name}` }))
    this.params.push(...groups)
    if (groups.length > 0) {
      const entry = leafEntry(type, label, groups, from.shape)
      this.ledger.push(entry)
      this.kinds.set(entry, type)
    }
    return this.show(id, label, kind, result.output, [from], { params: groups.map(whole), formula: opFormula(type, from.shape, result.output, values), ...(OP_NOTES[type] ? { note: OP_NOTES[type] } : {}), ...extra })
  }

  conv(id: string, label: string, from: Tensor, out: number, kernel: number, stride = 1, padding = 0, bias = true, groups = 1, extra?: Partial<InternalNode>) {
    return this.op(id, label, 'linear', from, 'Conv2d', {
      out_channels: out, kernel_size: kernel, stride, padding, bias, groups,
    }, extra)
  }

  activate(id: string, from: Tensor, activation: string) {
    return this.show(id, activation, 'activation', from.shape, [from], { formula: ACTIVATIONS[activation] })
  }

  block(id: string, label: string, from: Tensor[], child: VisionGraph, output: Tensor, subtitle?: string, extra?: Partial<InternalNode>) {
    this.params.push(...child.params)
    const entry = blockEntry(label, child.ledger, child.ledger.map((e) => child.kinds.get(e) ?? ''))
    if (entry.count > 0) this.ledger.push(entry)
    return this.show(id, label, 'block', output.shape, from, { note: subtitle, ...extra, detail: child.graph(id, label, subtitle) })
  }

  graph(id: string, title: string, subtitle?: string): InternalGraph {
    return { id, title, subtitle, nodes: this.nodes, edges: this.edges, repeat: 1 }
  }

  /** Top-level breakdown, with each block's direct children when the layer is small. */
  breakdown(expand?: boolean): ExplainStep[] {
    return ledgerSteps(this.ledger, expand)
  }

  finish(id: string, title: string, output: Tensor, outputs: Output[] = [['Chain output', output]], dimensions: ExplainStep[] = [], stages: ExplainStep[] = this.breakdown(), subtitle?: string): ComputeResult {
    const parts = this.ledger.filter((e) => e.count > 0)
    const buffers = this.params.filter((p) => p.kind === 'buffer').reduce((total, p) => total + p.count, 0)
    const total = parts.reduce((sum, e) => sum + e.count, 0)
    return {
      output: output.shape,
      params: this.params,
      explain: [
        { title: 'Dimensions', steps: [...outputs.map(([label, tensor]) => ({ label, result: shapeTex(tensor.shape) })), ...dimensions] },
        {
          title: 'Parameters',
          steps: [
            ...stages,
            {
              label: 'Total weights and biases',
              formula: parts.length > 1 ? '\\sum_i P_i' : undefined,
              substitution: parts.length > 1 && parts.length <= 8 ? parts.map((e) => n(e.count)).join(' + ') : undefined,
              result: n(total),
            },
            ...(buffers > 0 ? [{ label: 'Running mean and variance of the BatchNorm layers: stored values that are updated but not trained, so they are not in the total above', formula: '\\sum 2C_{BN}', result: n(buffers) }] : []),
          ],
        },
      ],
      internals: { graphs: [this.graph(id, title, subtitle)] },
    }
  }
}
