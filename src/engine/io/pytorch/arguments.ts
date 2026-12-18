/** Bind PyTorch call arguments to signatures and read them as validated static values. */

import type { ParamValue } from '../../types'
import type { Expr } from './parser'

export class Unsup extends Error {
  constructor(readonly reason: string) {
    super(reason)
  }
}

export function fmtExpr(e: Expr): string {
  switch (e.k) {
    case 'num': return String(e.v)
    case 'bool': return e.v ? 'True' : 'False'
    case 'none': return 'None'
    case 'str': return JSON.stringify(e.v)
    case 'seq': return `(${e.items.map(fmtExpr).join(', ')})`
    case 'name': return e.name
    case 'call': return e.text
    case 'lastStep': return `${fmtExpr(e.receiver)}[:, -1, :]`
    case 'bad': return e.text
  }
}

/** Bound arguments of one layer call, with typed accessors that raise `Unsup` on misuse. */
export class Args {
  used = new Set<string>()
  constructor(
    readonly m: Map<string, Expr>,
    readonly cls: string,
  ) {}

  private get(n: string, required: boolean): Expr | undefined {
    this.used.add(n)
    const e = this.m.get(n)
    if (e === undefined || e.k === 'none') {
      if (required && e === undefined) throw new Unsup(`Required argument "${n}" is missing.`)
      if (required) throw new Unsup(`Argument "${n}" cannot be None.`)
      return undefined
    }
    if (e.k === 'bad') throw new Unsup(e.reason)
    if (e.k === 'name') throw new Unsup(`Argument "${n}" is the variable "${e.name}": its value cannot be resolved statically.`)
    return e
  }
  has(n: string): boolean {
    return this.m.has(n)
  }
  raw(n: string): Expr | undefined {
    this.used.add(n)
    return this.m.get(n)
  }
  int(n: string, required = false): number | undefined {
    const e = this.get(n, required)
    if (e === undefined) return undefined
    if (e.k !== 'num' || !e.int || !Number.isSafeInteger(e.v)) throw new Unsup(`Argument "${n}" must be a safe integer (got ${fmtExpr(e)}).`)
    return e.v
  }
  float(n: string, required = false): number | undefined {
    const e = this.get(n, required)
    if (e === undefined) return undefined
    if (e.k !== 'num' || !Number.isFinite(e.v)) throw new Unsup(`Argument "${n}" must be a finite number (got ${fmtExpr(e)}).`)
    return e.v
  }
  bool(n: string): boolean | undefined {
    const e = this.get(n, false)
    if (e === undefined) return undefined
    if (e.k !== 'bool') throw new Unsup(`Argument "${n}" must be True or False (got ${fmtExpr(e)}).`)
    return e.v
  }
  str(n: string): string | undefined {
    const e = this.get(n, false)
    if (e === undefined) return undefined
    if (e.k !== 'str') throw new Unsup(`Argument "${n}" must be a string (got ${fmtExpr(e)}).`)
    return e.v
  }
  /** Integer or tuple of integers → number | number[]. */
  ints(n: string, required = false): number | number[] | undefined {
    const e = this.get(n, required)
    if (e === undefined) return undefined
    if (e.k === 'num' && e.int && Number.isSafeInteger(e.v)) return e.v
    if (e.k === 'seq') {
      const out: number[] = []
      for (const it of e.items) {
        if (it.k === 'name') throw new Unsup(`Argument "${n}" contains the variable "${it.name}": its value cannot be resolved statically.`)
        if (it.k !== 'num' || !it.int || !Number.isSafeInteger(it.v)) throw new Unsup(`Argument "${n}" must contain only safe integers (got ${fmtExpr(e)}).`)
        out.push(it.v)
      }
      if (out.length === 0) throw new Unsup(`Argument "${n}" is empty.`)
      return out.length === 1 ? out[0] : out
    }
    throw new Unsup(`Argument "${n}" must be an integer or a tuple of integers (got ${fmtExpr(e)}).`)
  }
}

export interface BuildCtx {
  warn(msg: string): void
  checkInput(argument: string, axis: number, size: number | number[]): void
  /** Resolve the first argument of nn.TransformerEncoder/Decoder to a layer call. */
  resolveLayer(e: Expr | undefined, expected: string): { args: Args; ctx: BuildCtx }
}

export interface Spec {
  type: string
  sig: string[]
  /** Constructor dimensions that must match the input at the given axis. */
  declared?: { argument: string; axis: number; optional?: boolean }[]
  /** Arguments without any effect on shapes/param counts. */
  ignore?: string[]
  build(a: Args, ctx: BuildCtx): Record<string, ParamValue>
}

export function put(p: Record<string, ParamValue>, k: string, v: ParamValue | undefined) {
  if (v !== undefined) p[k] = v
}

export function bindArgs(call: Extract<Expr, { k: 'call' }>, spec: Pick<Spec, 'sig'>, cls: string): Args {
  const m = new Map<string, Expr>()
  let pos = 0
  for (const arg of call.args) {
    if (arg.star) throw new Unsup('`*args` / `**kwargs` unpacking cannot be analysed statically.')
    if (arg.name === undefined) {
      if (pos >= spec.sig.length) throw new Unsup(`Too many positional arguments for nn.${cls}.`)
      const name = spec.sig[pos++]
      if (m.has(name)) throw new Unsup(`Argument "${name}" given twice.`)
      m.set(name, arg.value)
    } else {
      if (m.has(arg.name)) throw new Unsup(`Argument "${arg.name}" given twice.`)
      m.set(arg.name, arg.value)
    }
  }
  return new Args(m, cls)
}

export function checkDeclaredInputs(args: Args, spec: Spec, ctx: BuildCtx) {
  for (const { argument, axis, optional } of spec.declared ?? []) {
    if (optional && !args.has(argument)) continue
    ctx.checkInput(argument, axis, args.int(argument, true)!)
  }
}
