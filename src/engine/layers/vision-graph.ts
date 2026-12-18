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

  constructor(readonly ctx: ComputeContext, readonly prefix = '') {}

  show(id: string, label: string, kind: InternalNode['kind'], shape: Shape, from: Tensor[] = [], extra: Partial<InternalNode> = {}): Tensor {
    this.nodes.push(node(id, label, kind, [shape], [], undefined, undefined, extra))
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
    return this.show(id, label, kind, result.output, [from], { params: groups.map(whole), ...extra })
  }

  conv(id: string, label: string, from: Tensor, out: number, kernel: number, stride = 1, padding = 0, bias = true, groups = 1, extra?: Partial<InternalNode>) {
    return this.op(id, label, 'linear', from, 'Conv2d', {
      out_channels: out, kernel_size: kernel, stride, padding, bias, groups,
    }, extra)
  }

  activate(id: string, from: Tensor, activation: string) {
    return this.show(id, activation, 'activation', from.shape, [from])
  }

  block(id: string, label: string, from: Tensor[], child: VisionGraph, output: Tensor, subtitle?: string, extra?: Partial<InternalNode>) {
    this.params.push(...child.params)
    return this.show(id, label, 'block', output.shape, from, { ...extra, detail: child.graph(id, label, subtitle) })
  }

  graph(id: string, title: string, subtitle?: string): InternalGraph {
    return { id, title, subtitle, nodes: this.nodes, edges: this.edges, repeat: 1 }
  }

  finish(id: string, title: string, output: Tensor, outputs: Output[] = [['Chain output', output]], dimensions: ExplainStep[] = [], stages: ExplainStep[] = [], subtitle?: string): ComputeResult {
    return {
      output: output.shape,
      params: this.params,
      explain: [
        { title: 'Dimensions', steps: [...outputs.map(([label, tensor]) => ({ label, result: shapeTex(tensor.shape) })), ...dimensions] },
        { title: 'Parameters', steps: [...stages, ...parameterSteps([['Total weights and biases', this.params]])] },
      ],
      internals: { graphs: [this.graph(id, title, subtitle)] },
    }
  }
}
