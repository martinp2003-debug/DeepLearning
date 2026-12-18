/** Lower constructor calls and containers into serial engine layers. */

import { bindArgs, fmtExpr, Unsup, type BuildCtx, type Spec } from './arguments'
import { dangerousRoot, dangerReason, GENERATIVE_HINTS, KNOWN_UNSUPPORTED, stripNn, visionFactoryReason } from './call-names'
import { report, uniqueId, type Scope } from './model'
import type { Expr } from './parser'
import { CLASSIC_SPECS } from './specs-classic'
import { SEQUENCE_SPECS } from './specs-sequence'
import { SPATIAL_SPECS } from './specs-spatial'

export const SPECS: Record<string, Spec> = { ...SPATIAL_SPECS, ...CLASSIC_SPECS, ...SEQUENCE_SPECS }

interface NameCtx {
  /** Base for generated ids (attribute or OrderedDict key). */
  name?: string
  /** Prefix for unnamed items of a container. */
  prefix?: string
}

export function addModule(sc: Scope, e: Expr, nc: NameCtx): void {
  const { acc } = sc
  switch (e.k) {
    case 'bad':
      report(acc, e.line, e.text, dangerousRoot(e.root) ? dangerReason(dangerousRoot(e.root)!) : e.reason)
      return
    case 'name': {
      const v = acc.vars.get(e.name) ?? sc.globals.get(e.name)
      if (v && v.k === 'call') return addModule(sc, v, nc)
      report(acc, e.line, e.name, `"${e.name}" is not a layer defined earlier in this file: its value cannot be resolved statically.`)
      return
    }
    case 'call':
      return addCall(sc, e, nc)
    default:
      report(acc, 1, fmtExpr(e), 'Value is not a layer.')
  }
}

function addCall(sc: Scope, call: Extract<Expr, { k: 'call' }>, nc: NameCtx): void {
  const { acc } = sc
  const { cls, qualified } = stripNn(call.fn)
  const danger = dangerousRoot(call.fn)
  if (danger) return report(acc, call.line, call.text, dangerReason(danger))
  const vision = visionFactoryReason(call.fn)
  if (vision) return report(acc, call.line, call.text, vision)

  if (cls === 'Sequential' && (qualified || !(cls in SPECS))) {
    const prefix = nc.name ? nc.name : nc.prefix
    call.args.forEach((arg, i) => {
      if (arg.star) return report(acc, call.line, call.text, '`*args` / `**kwargs` unpacking cannot be analysed statically.')
      if (arg.name) return report(acc, call.line, call.text, `Keyword argument "${arg.name}" is not supported in nn.Sequential.`)
      const v = arg.value
      if (v.k === 'call' && stripNn(v.fn).cls === 'OrderedDict' && v.args.length === 1) return addOrdered(sc, v, prefix)
      addModule(sc, v, { name: undefined, prefix: prefix ? `${prefix}_${i}` : undefined })
    })
    return
  }
  if (cls === 'ModuleList') {
    acc.warnings.push('nn.ModuleList: list order is used as layer order.')
    const first = call.args[0]?.value
    if (!first) return
    if (first.k === 'seq') first.items.forEach((it, i) => addModule(sc, it, { prefix: nc.name ?? `${nc.prefix ?? 'ml'}_${i}` }))
    else report(acc, call.line, call.text, 'nn.ModuleList argument must be a list literal.')
    return
  }
  if (cls === 'OrderedDict') return addOrdered(sc, call, nc.name ?? nc.prefix)

  const spec = SPECS[cls]
  if (!spec || (!qualified && !isBareKnown(cls))) {
    const hint = GENERATIVE_HINTS[cls.split('.').pop()!]
    if (qualified) report(acc, call.line, call.text, `Unknown or unsupported layer "nn.${cls}"${KNOWN_UNSUPPORTED[cls] ? `: ${KNOWN_UNSUPPORTED[cls]}` : '.'}`)
    else if (hint) report(acc, call.line, call.text, `Custom module "${call.fn}": its arguments cannot be analysed statically. Add the ${hint} layer by hand.`)
    else report(acc, call.line, call.text, `Custom module or function call "${call.fn}": cannot be analysed statically.`)
    return
  }
  const built = buildFromCall(sc, call, spec, cls)
  if (!built) return
  acc.layers.push({ id: uniqueId(acc, nc.name ?? (nc.prefix ? nc.prefix : undefined)), type: spec.type, params: built.params })
  acc.warnings.push(...built.warnings)
}

/** Bare names (after `from torch.nn import Conv2d`) are accepted only when they match a catalog class. */
function isBareKnown(cls: string): boolean {
  return cls in SPECS
}

function addOrdered(sc: Scope, call: Extract<Expr, { k: 'call' }>, prefix: string | undefined) {
  const list = call.args[0]?.value
  if (!list || list.k !== 'seq') return report(sc.acc, call.line, call.text, 'OrderedDict must be given a list of (name, layer) tuples.')
  for (const it of list.items) {
    if (it.k === 'seq' && it.items.length === 2 && it.items[0].k === 'str') {
      addModule(sc, it.items[1], { name: it.items[0].v, prefix })
    } else if (it.k === 'bad') addModule(sc, it, {})
    else report(sc.acc, call.line, fmtExpr(it), 'Expected a (name, layer) tuple with a string name.')
  }
}

function buildFromCall(sc: Scope, call: Extract<Expr, { k: 'call' }>, spec: Spec, cls: string) {
  const { acc } = sc
  const warnings: string[] = []
  const label = () => `Layer ${acc.layers.length + 1} (${cls})`
  const mkCtx = (): BuildCtx => ({
    warn: (m) => warnings.push(`${label()}: ${m}`),
    resolveLayer(e, expected) {
      let target = e
      if (target?.k === 'name') target = acc.vars.get(target.name) ?? sc.globals.get(target.name)
      if (!target || target.k !== 'call' || stripNn(target.fn).cls !== expected)
        throw new Unsup(`First argument must be an nn.${expected}(...) call or a variable assigned earlier to one.`)
      const innerSpec = SPECS[expected]
      return { args: bindArgs(target, innerSpec, expected), ctx: mkCtx() }
    },
  })
  try {
    const args = bindArgs(call, spec, cls)
    const ctx = mkCtx()
    const params = spec.build(args, ctx)
    for (const d of spec.declared ?? []) {
      const e = args.raw(d)
      if (e) {
        args.int(d, true)
        ctx.warn(`${d} declared = ${fmtExpr(e)} (ignored: inferred from the previous layer).`)
      }
    }
    for (const n of args.m.keys()) {
      if (!args.used.has(n) && !(spec.ignore ?? []).includes(n) && !['device', 'dtype'].includes(n))
        ctx.warn(`argument "${n}" is ignored (no effect on shapes or parameter counts).`)
    }
    // merge the ctx warnings pushed through closures
    return { params, warnings }
  } catch (err) {
    if (err instanceof Unsup) {
      report(acc, call.line, call.text, `nn.${cls}: ${err.reason}`)
      return null
    }
    throw err
  }
}
