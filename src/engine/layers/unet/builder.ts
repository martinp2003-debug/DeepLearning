import type { InternalNode, InternalEdge, ParamGroup, ParamGroupKind, InternalParam, Shape } from '../../types'
import type { UNetConfig } from './config'
import { group } from '../../tex'
import { whole } from '../../internals'

export const merge = (...parts: Part[]): Part => ({ nodes: parts.flatMap((p) => p.nodes), edges: parts.flatMap((p) => p.edges) })

export interface Part {
  nodes: InternalNode[]
  edges: InternalEdge[]
}

/** Collects the parameters of one network (`prefix`), all trainable or all frozen. */
export class Builder {
  readonly params: ParamGroup[] = []
  constructor(
    readonly cfg: UNetConfig,
    readonly prefix = '',
    readonly trainable = true,
  ) {}

  add(name: string, kind: ParamGroupKind, shape: number[]): InternalParam {
    const g = group(this.prefix + name, kind, shape, this.trainable)
    this.params.push(g)
    return whole(g)
  }
  /** Weight and optional bias of a Linear (k = 0), a convolution, or a norm (inp = 0). */
  op(name: string, out: number, inp: number, k = 0, bias = true): InternalParam[] {
    const shape = inp === 0 ? [out] : k ? [out, inp, k, k] : [out, inp]
    const w = this.add(`${name}.weight`, 'weight', shape)
    return bias ? [w, this.add(`${name}.bias`, 'bias', [out])] : [w]
  }
  count(prefix: string): number {
    return this.params.filter((g) => g.name.startsWith(this.prefix + prefix)).reduce((a, g) => a + g.count, 0)
  }

  get text(): Shape {
    return [this.cfg.N, this.cfg.contextLength, this.cfg.context]
  }
  /** Feature map of level i with c channels. */
  map(level: number, c: number): Shape {
    return [this.cfg.N, c, this.cfg.H / 2 ** level, this.cfg.W / 2 ** level]
  }
}
