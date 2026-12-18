/** Lower a supported forward body atomically, retaining constructor order on any diagnostic. */

import type { ParamValue } from '../../types'
import { bindArgs, Unsup, type Spec } from './arguments'
import { dangerReason, stripNn, SUSPICIOUS } from './call-names'
import { addModule, SPECS } from './constructors'
import type { Stmt } from './lexer'
import { newAcc, report, uniqueId, type Acc, type Scope } from './model'
import { isConstant, Parser, type Expr } from './parser'
import { BLOCK_KEYWORDS, parameters, splitAssign, stmtText } from './statements'

const FUNCTIONAL: Record<string, Spec> = {
  relu: SPECS.ReLU,
  relu6: SPECS.ReLU6,
  gelu: SPECS.GELU,
  silu: SPECS.SiLU,
  sigmoid: SPECS.Sigmoid,
  tanh: SPECS.Tanh,
  softmax: { ...SPECS.Softmax, sig: ['dim', '_stacklevel', 'dtype'], ignore: ['_stacklevel', 'dtype'] },
  dropout: { ...SPECS.Dropout, sig: ['p', 'training', 'inplace'], ignore: ['training', 'inplace'] },
  max_pool2d: { ...SPECS.MaxPool2d, sig: ['kernel_size', 'stride', 'padding', 'dilation', 'ceil_mode', 'return_indices'] },
  avg_pool2d: SPECS.AvgPool2d,
  adaptive_avg_pool2d: SPECS.AdaptiveAvgPool2d,
  flatten: { ...SPECS.Flatten, build: (a) => ({ start_dim: a.int('start_dim') ?? 0, end_dim: a.int('end_dim') ?? -1 }) },
}

function appendLayer(acc: Acc, type: string, params: Record<string, ParamValue>) {
  acc.layers.push({ id: uniqueId(acc, undefined), type, params })
}

/** Lower one tensor expression, inside out, into the existing serial layer model. */
function lowerForward(sc: Scope, e: Expr, input: string): void {
  if (e.k === 'name' && e.name === input) return
  if (e.k === 'bad') throw new Unsup(`Forward must be a single tensor chain. ${e.reason}`)
  if (e.k !== 'call') throw new Unsup(`Expected a call on the current tensor "${input}".`)
  if (e.fn === 'torch.cat' || e.fn === 'torch.concat' || e.fn === 'torch.concatenate')
    throw new Unsup(`${e.fn} merges tensors. Forward must be a single tensor chain.`)
  const module = sc.acc.modules.get(e.fn)
  if (module) {
    if (e.args.length !== 1 || e.args[0].star || e.args[0].name)
      throw new Unsup(`${e.fn} must be called with one positional tensor argument.`)
    lowerForward(sc, e.args[0].value, input)
    if (module.k === 'call' && stripNn(module.fn).cls === 'ModuleList')
      throw new Unsup('nn.ModuleList cannot be called as a single layer.')
    const before = sc.acc.unsupported.length
    addModule(sc, module, { name: e.fn.slice(5) })
    if (sc.acc.unsupported.length !== before)
      throw new Unsup(sc.acc.unsupported.splice(before).map((u) => u.reason).join(' '))
    return
  }

  const method = e.fn.startsWith(`${input}.`) ? e.fn.slice(input.length + 1) : undefined
  const functional = /^(?:F|torch(?:\.nn\.functional)?|nn\.functional|functional)\.(\w+)$/.exec(e.fn)?.[1]
  if (method === 'view' || method === 'reshape' || e.fn === 'torch.reshape') {
    const bound = e.fn === 'torch.reshape' ? bindArgs(e, { ...SPECS.Flatten, sig: ['input', 'shape'] }, e.fn) : null
    const source = bound?.raw('input')
    if (bound) {
      if (!source || [...bound.m.keys()].some((k) => k !== 'input' && k !== 'shape'))
        throw new Unsup('torch.reshape requires an input tensor and a shape.')
      lowerForward(sc, source, input)
    } else if (e.args.some((arg) => arg.name || arg.star)) {
      throw new Unsup('Use a positional shape tuple or dimensions with view/reshape.')
    }
    const shapeArgs = bound ? [bound.raw('shape')] : e.args.map((arg) => arg.value)
    const dims = shapeArgs.length === 1 && shapeArgs[0]?.k === 'seq' ? shapeArgs[0].items : shapeArgs
    const batch = dims[0]
    const batchArg = batch?.k === 'call' ? batch.args[0] : undefined
    if (source && (source.k !== 'name' || source.name !== input))
      throw new Unsup('Reshape must preserve the batch of the current tensor.')
    if (batch?.k !== 'call' || batch.fn !== `${input}.size` || batch.args.length !== 1 ||
      batchArg?.name || batchArg?.star || batchArg?.value.k !== 'num' || batchArg.value.v !== 0)
      throw new Unsup('Use x.size(0) or x.shape[0] as the first reshape dimension to preserve the batch.')
    const shape = dims.slice(1).map((d) => {
      if (d?.k !== 'num' || !d.int || !Number.isSafeInteger(d.v) || (d.v !== -1 && d.v < 1))
        throw new Unsup('Reshape dimensions after the batch must be positive integers or one -1.')
      return d.v
    })
    if (shape.length === 0 || shape.filter((d) => d === -1).length > 1)
      throw new Unsup('Use at least one reshape dimension after the batch, with at most one -1.')
    appendLayer(sc.acc, 'Reshape', { shape })
    return
  }

  if (method === 'mean' || e.fn === 'torch.mean') {
    const isFunction = method !== 'mean'
    const a = bindArgs(e, { ...SPECS.Flatten, sig: isFunction ? ['input', 'dim', 'keepdim'] : ['dim', 'keepdim'] }, e.fn)
    if ([...a.m.keys()].some((n) => !['input', 'dim', 'keepdim'].includes(n)))
      throw new Unsup('Only dim and keepdim are supported for spatial mean.')
    const dims = a.ints('dim', true)
    const keep = a.bool('keepdim')
    if (!Array.isArray(dims) || !['2,3', '-2,-1'].includes([...dims].sort((a, b) => a - b).join(',')))
      throw new Unsup('Only mean over the two spatial dimensions of a 2D feature map is supported.')
    if (isFunction) {
      const source = a.raw('input')
      if (!source) throw new Unsup('torch.mean requires an input tensor.')
      lowerForward(sc, source, input)
    }
    appendLayer(sc.acc, 'AdaptiveAvgPool2d', { output_size: 1 })
    if (!keep) appendLayer(sc.acc, 'Flatten', { start_dim: 1 })
    return
  }

  const spec = method === 'flatten' ? FUNCTIONAL.flatten : functional && Object.hasOwn(FUNCTIONAL, functional) ? FUNCTIONAL[functional] : undefined
  if (!spec) throw new Unsup(`Call "${e.fn}" is unsupported in a straight-line forward().`)
  const a = bindArgs(e, method ? spec : { ...spec, sig: ['input', ...spec.sig] }, e.fn)
  if (!method) {
    const source = a.raw('input')
    if (!source) throw new Unsup(`${e.fn} requires an input tensor.`)
    lowerForward(sc, source, input)
    a.m.delete('input')
  }
  for (const [name, value] of a.m) {
    if (!spec.sig.includes(name) || !isConstant(value))
      throw new Unsup(value.k === 'bad' ? value.reason : `Argument "${name}" of ${e.fn} must be a supported static value.`)
  }
  if (functional === 'max_pool2d' && a.bool('return_indices'))
    throw new Unsup('max_pool2d with return_indices=True returns multiple tensors.')
  if (functional === 'softmax') a.int('dim', true)
  const params = spec.build(a, { warn: () => {}, resolveLayer: () => { throw new Unsup('Expected a tensor operation.') } })
  if (spec.type === 'Flatten' && params.start_dim === 0)
    throw new Unsup('Flatten from dimension 0 merges the batch. Use start_dim=1 to keep it.')
  appendLayer(sc.acc, spec.type, params)
}

export function applyForward(acc: Acc, code: string, globals: Map<string, Expr>, globalConstants: Map<string, Expr>) {
  if (!acc.forward) return
  const { header, body } = acc.forward
  const signature = parameters(header)
  const param = signature?.[1]
  const input = param?.[0]?.text
  const forward = newAcc(acc.name)
  forward.modules = acc.modules
  forward.vars = acc.vars
  const sc: Scope = { acc: forward, globals }
  const skip = (st: Stmt, reason: string) => report(acc, st.line, stmtText(code, st), reason)
  const originalCount = acc.unsupported.length
  if (signature?.length !== 2 || signature[0]?.length !== 1 || signature[0][0].text !== 'self' ||
    !input || param?.[0]?.kind !== 'name' || (param.length > 1 && param[1].text !== ':')) {
    skip(header, 'Expected one tensor input: forward(self, x).')
  } else {
    let returned = false
    const bodyIndent = body[0]?.indent
    for (const [i, st] of body.entries()) {
      const first = st.toks[0]
      if (i === 0 && first.kind === 'str') continue
      const returning = first.text === 'return'
      const assign = splitAssign(st.toks)
      const danger = st.toks.find((t) => t.kind === 'name' && SUSPICIOUS.has(t.text))
      if (danger) skip(st, dangerReason(danger.text))
      else if (Object.hasOwn(BLOCK_KEYWORDS, first.text)) skip(st, BLOCK_KEYWORDS[first.text])
      else if (st.indent !== bodyIndent || returned) skip(st, 'Statement is outside the straight-line forward chain.')
      else if (assign.selfAttr || (!returning && assign.target !== input))
        skip(st, `Assign each operation back to "${input}" or return the result directly.`)
      else {
        const expr = new Parser(assign.exprToks, code, (name) => name === input ? undefined : globalConstants.get(name), input).parseWhole()
        try {
          lowerForward(sc, expr, input)
        } catch (error) {
          if (!(error instanceof Unsup)) throw error
          skip(st, error.reason)
        }
        returned = returning
      }
    }
    if (!returned) skip(header, 'Forward must end with a return of the current tensor or a call on it.')
  }
  if (acc.unsupported.length !== originalCount) {
    acc.warnings.push(`${acc.name}.forward() is not a supported straight-line chain. Layers are listed in __init__ order.`)
    return
  }
  const initLayerWarnings = /^Layer \d+ \(/
  acc.warnings = acc.warnings.filter((w) => !initLayerWarnings.test(w)).concat(forward.warnings)
  acc.layers = forward.layers
}
