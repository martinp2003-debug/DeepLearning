/**
 * Helpers for the "inside view" of composite layers (see `Internals` in types.ts).
 *
 * A layer describes what happens inside it as one or more small graphs of nodes (operations with
 * their output shapes, formula and the parameter tensors they own) linked by edges. Every
 * parameter of the layer is owned by exactly one node of exactly one graph copy, so
 * `internalsParamTotal(internals)` equals the layer's parameter count (checked by tests).
 */
import { product } from './tex'
import type { InternalGraph, InternalNode, InternalParam, Internals, ParamGroup } from './types'

/** The whole tensor `g` as owned by a node. */
export function whole(g: ParamGroup): InternalParam {
  return { name: g.name, shape: [...g.shape], count: g.count }
}

/** A slice of tensor `g` (e.g. the Q rows of `in_proj_weight`). */
export function slice(g: ParamGroup, sliceText: string, shape: number[]): InternalParam {
  return { name: g.name, slice: sliceText, shape, count: product(shape) }
}

/** Drop undefined entries (optional biases) from a param list. */
export function owned(...ps: (InternalParam | undefined | false)[]): InternalParam[] {
  return ps.filter((p): p is InternalParam => !!p)
}

/** Params of one node, including those of its detail graph (once, not × the node's graph repeat). */
export function nodeParamTotal(n: InternalNode): number {
  return n.params.reduce((a, p) => a + p.count, 0) + (n.detail ? graphParamTotal(n.detail) : 0)
}

/** Params of all copies of a graph: repeat × Σ nodes. */
export function graphParamTotal(g: InternalGraph): number {
  return g.repeat * g.nodes.reduce((a, n) => a + nodeParamTotal(n), 0)
}

export function internalsParamTotal(i: Internals): number {
  return i.graphs.reduce((a, g) => a + graphParamTotal(g), 0)
}

/**
 * Sum of counts per tensor name over one copy of every graph (detail graphs included).
 * Lets tests check that slices of a tensor add up to the whole ParamGroup.
 */
export function ownedTensorCounts(i: Internals): Map<string, number> {
  const m = new Map<string, number>()
  const visit = (g: InternalGraph) => {
    for (const n of g.nodes) {
      for (const p of n.params) m.set(p.name, (m.get(p.name) ?? 0) + p.count)
      if (n.detail) visit(n.detail)
    }
  }
  i.graphs.forEach(visit)
  return m
}
