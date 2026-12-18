/** Lower constructor calls and containers into serial engine layers. */

import { bindArgs, checkDeclaredInputs, fmtExpr, Unsup, type BuildCtx, type Spec } from './arguments'
import { dangerousRoot, dangerReason, GENERATIVE_HINTS, KNOWN_UNSUPPORTED, stripNn, visionFactoryReason } from './call-names'
import { report, uniqueId, type Scope } from './model'
import type { Expr } from './parser'
import { CLASSIC_SPECS } from './specs-classic'
import { SEQUENCE_SPECS } from './specs-sequence'
import { SPATIAL_SPECS } from './specs-spatial'
import type { InputConstraint } from '../../types'

export const SPECS: Record<string, Spec> = { ...SPATIAL_SPECS, ...CLASSIC_SPECS, ...SEQUENCE_SPECS }

interface NameCtx {
  /** Base for generated ids (attribute or OrderedDict key). */
  name?: string
  /** Prefix for unnamed items of a container. */
  prefix?: string
}

export function moduleListItems(e: Expr): Expr[] | undefined {
  if (e.k !== 'call' || stripNn(e.fn).cls !== 'ModuleList') return undefined
  const first = e.args[0]?.value
  return first === undefined ? [] : first.k === 'seq' ? first.items : undefined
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

  if (cls === 'Sequential') {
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
    const items = moduleListItems(call)
    if (items) items.forEach((it, i) => addModule(sc, it, { prefix: `${nc.name ?? nc.prefix ?? 'ml'}_${i}` }))
    else report(acc, call.line, call.text, 'nn.ModuleList argument must be a list literal.')
    return
  }
  if (cls === 'OrderedDict') return addOrdered(sc, call, nc.name ?? nc.prefix)

  const spec = Object.hasOwn(SPECS, cls) ? SPECS[cls] : undefined
  if (!spec) {
    const leaf = cls.split('.').pop()!
    const hint = Object.hasOwn(GENERATIVE_HINTS, leaf) ? GENERATIVE_HINTS[leaf] : undefined
    const explanation = Object.hasOwn(KNOWN_UNSUPPORTED, cls) ? KNOWN_UNSUPPORTED[cls] : undefined
    if (qualified) report(acc, call.line, call.text, `Unknown or unsupported layer "nn.${cls}"${explanation ? `: ${explanation}` : '.'}`)
    else if (hint) report(acc, call.line, call.text, `Custom module "${call.fn}": its arguments cannot be analysed statically. Add the ${hint} layer by hand.`)
    else report(acc, call.line, call.text, `Custom module or function call "${call.fn}": cannot be analysed statically.`)
    return
  }
  const built = buildFromCall(sc, call, spec, cls)
  if (!built) return
  const { params, inputConstraints, warnings } = built
  acc.layers.push({
    id: uniqueId(acc, nc.name ?? nc.prefix), type: spec.type, params,
    ...(inputConstraints.length ? { inputConstraints } : {}),
  })
  acc.warnings.push(...warnings)
}

function addOrdered(sc: Scope, call: Extract<Expr, { k: 'call' }>, prefix: string | undefined) {
  const list = call.args[0]?.value
  if (!list || list.k !== 'seq') return report(sc.acc, call.line, call.text, 'OrderedDict must be given a list of (name, layer) tuples.')
  const entries = new Map<string, Expr>()
  for (const it of list.items) {
    if (it.k === 'seq' && it.items.length === 2 && it.items[0].k === 'str') {
      entries.set(it.items[0].v, it.items[1])
    } else if (it.k === 'bad') addModule(sc, it, {})
    else report(sc.acc, call.line, fmtExpr(it), 'Expected a (name, layer) tuple with a string name.')
  }
  for (const [name, value] of entries) addModule(sc, value, { name, prefix })
}

function buildFromCall(sc: Scope, call: Extract<Expr, { k: 'call' }>, spec: Spec, cls: string) {
  const { acc } = sc
  const warnings: string[] = []
  const inputConstraints: InputConstraint[] = []
  const label = () => `Layer ${acc.layers.length + 1} (${cls})`
  const mkCtx = (): BuildCtx => ({
    warn: (m) => warnings.push(`${label()}: ${m}`),
    checkInput(argument, axis, size) {
      const sizes = Array.isArray(size) ? size : [size]
      if (sizes.some((value) => value < 0))
        throw new Unsup(`Argument "${argument}" cannot contain negative dimensions.`)
      inputConstraints.push({ argument, axis, sizes })
      warnings.push(`${label()}: ${argument} declared = ${sizes.join('×')} (checked against the propagated input shape).`)
    },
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
    checkDeclaredInputs(args, spec, ctx)
    const params = spec.build(args, ctx)
    for (const n of args.m.keys()) {
      if (!args.used.has(n) && !(spec.ignore ?? []).includes(n) && !['device', 'dtype'].includes(n))
        ctx.warn(`argument "${n}" is not modelled. Its effect on shapes or parameter counts has not been verified.`)
    }
    return { params, inputConstraints, warnings }
  } catch (err) {
    if (err instanceof Unsup) {
      report(acc, call.line, call.text, `nn.${cls}: ${err.reason}`)
      return null
    }
    throw err
  }
}
