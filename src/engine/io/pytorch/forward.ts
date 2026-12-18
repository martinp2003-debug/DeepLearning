/** Trace supported forward statements as one serial tensor chain. */

import { bindArgs, Unsup } from './arguments'
import { dangerReason, stripNn, SUSPICIOUS } from './call-names'
import { addModule, SPECS, moduleListItems } from './constructors'
import { lowerOperation } from './forward-operations'
import type { Stmt } from './lexer'
import { newAcc, report, type Acc, type Scope } from './model'
import { Parser, type Expr } from './parser'
import { BLOCK_KEYWORDS, parameters, splitAssign, stmtText } from './statements'
import { reportInventory, storesParameters, type Invocation } from './forward-inventory'

interface Trace {
  locals: Map<string, number>
  calls: Map<Expr, Invocation>
  recurrent?: number
}

function requireCurrentTensor(sc: Scope, trace: Trace, name: string) {
  if (trace.locals.get(name) !== sc.acc.layers.length)
    throw new Unsup(`"${name}" is not the current tensor. Forward must be a single tensor chain.`)
}

function lowerForward(sc: Scope, e: Expr, trace: Trace): void {
  if (e.k === 'name') return requireCurrentTensor(sc, trace, e.name)
  if (e.k === 'bad') throw new Unsup(`Forward must be a single tensor chain. ${e.reason}`)
  if (e.k === 'lastStep') {
    lowerForward(sc, e.receiver, trace)
    if (trace.recurrent !== sc.acc.layers.length)
      throw new Unsup('Last-step selection requires the current batch-first GRU or LSTM sequence.')
    const last = sc.acc.layers.at(-1)!
    last.params.return_sequences = false
    // The slice is folded into the row, so earlier names for the full sequence are stale.
    for (const [name, position] of trace.locals) {
      if (position === sc.acc.layers.length) trace.locals.set(name, -1)
    }
    trace.recurrent = undefined
    return
  }
  if (e.k !== 'call') throw new Unsup('Forward must be a single tensor chain.')
  if (['torch.cat', 'torch.concat', 'torch.concatenate'].includes(e.fn))
    throw new Unsup(`${e.fn} merges tensors. Forward must be a single tensor chain.`)

  const module = e.receiver ? undefined : sc.acc.modules.get(e.fn)
  if (module) {
    if (e.args.length !== 1 || e.args[0].star || e.args[0].name)
      throw new Unsup(`${e.fn} must be called with one positional tensor argument.`)
    lowerForward(sc, e.args[0].value, trace)
    const type = module.k === 'call' ? stripNn(module.fn).cls : undefined
    if (type === 'ModuleList') throw new Unsup('nn.ModuleList cannot be called as a single layer.')
    const start = sc.acc.layers.length
    const before = sc.acc.unsupported.length
    addModule(sc, module, { name: e.fn.replace(/^self\./, '') })
    if (sc.acc.unsupported.length !== before)
      throw new Unsup(sc.acc.unsupported.splice(before).map((u) => u.reason).join(' '))
    const batchFirstRecurrent = module.k === 'call' && (type === 'GRU' || type === 'LSTM') &&
      bindArgs(module, SPECS[type], type).bool('batch_first') === true
    const previous = trace.calls.get(module)
    if (previous) previous.count++
    else trace.calls.set(module, {
      name: e.fn, count: 1, batchFirstRecurrent, parameterized: sc.acc.layers.slice(start).some(storesParameters),
    })
    return
  }

  const dot = e.fn.lastIndexOf('.')
  const namedReceiver = dot > 0 ? e.fn.slice(0, dot) : undefined
  const method = e.receiver ? e.fn : namedReceiver && trace.locals.has(namedReceiver) ? e.fn.slice(dot + 1) : undefined
  if (e.receiver) lowerForward(sc, e.receiver, trace)
  if (method && !e.receiver && namedReceiver) requireCurrentTensor(sc, trace, namedReceiver)
  const receiverName = e.receiver?.k === 'name' ? e.receiver.name : namedReceiver
  lowerOperation(sc, e, (source) => lowerForward(sc, source, trace), method, receiverName)
}

export function applyForward(acc: Acc, code: string, globals: Map<string, Expr>, globalConstants: Map<string, Expr>) {
  if (!acc.forward) return
  const { header, body } = acc.forward
  const signature = parameters(header)
  const param = signature?.[1]
  const input = param?.[0]?.text
  const forward = newAcc(acc.name)
  forward.modules = new Map(acc.modules)
  forward.vars = acc.vars
  for (const [name, module] of acc.modules) {
    moduleListItems(module)?.forEach((item, index) => forward.modules.set(`${name}[${index}]`, item))
  }
  const sc: Scope = { acc: forward, globals }
  const skip = (st: Stmt, reason: string) => report(acc, st.line, stmtText(code, st), reason)
  const originalCount = acc.unsupported.length
  const trace: Trace = { locals: new Map(), calls: new Map() }
  if (signature?.length !== 2 || signature[0]?.length !== 1 || signature[0][0].text !== 'self' ||
    !input || param?.[0]?.kind !== 'name' || (param.length > 1 && param[1].text !== ':')) {
    skip(header, 'Expected one tensor input: forward(self, x).')
  } else {
    trace.locals.set(input, 0)
    let returned = false
    const bodyIndent = body[0]?.indent
    const parse = (st: Stmt, returning: boolean) => {
      const assign = splitAssign(st.toks)
      const tuple = st.toks[0].kind === 'name' && st.toks[1]?.text === ',' &&
        st.toks[2]?.kind === 'name' && st.toks[3]?.text === '='
      const target = tuple ? st.toks[0].text : assign.target
      if (assign.selfAttr || (!returning && (!target || target.includes('.'))))
        throw new Unsup('Assign the current tensor to a local name or return it.')
      const toks = tuple ? st.toks.slice(4) : assign.exprToks
      const expr = new Parser(toks, code, (name) =>
        trace.locals.has(name) ? undefined : name.startsWith('self.') ? acc.constants.get(name) : globalConstants.get(name),
      input).parseWhole()
      lowerForward(sc, expr, trace)
      if (tuple) {
        const module = expr.k === 'call' && !expr.receiver ? forward.modules.get(expr.fn) : undefined
        if (!module || target === st.toks[2].text || !trace.calls.get(module)?.batchFirstRecurrent)
          throw new Unsup('Tuple unpacking requires a batch-first GRU or LSTM call and an ignored hidden state.')
        trace.recurrent = forward.layers.length
        trace.locals.set(st.toks[2].text, -1)
      }
      if (target) trace.locals.set(target, forward.layers.length)
    }
    for (let i = 0; i < body.length; i++) {
      const st = body[i]
      const first = st.toks[0]
      if (i === 0 && first.kind === 'str') continue
      try {
        const danger = st.toks.find((t) => t.kind === 'name' && SUSPICIOUS.has(t.text))
        if (danger) throw new Unsup(dangerReason(danger.text))
        if (st.indent !== bodyIndent || returned)
          throw new Unsup('Statement is outside the straight-line forward chain.')
        if (first.text === 'for') {
          const match = /^for\s+(\w+)\s+in\s+(self\.\w+)\s*:$/.exec(stmtText(code, st))
          const container = match && forward.modules.get(match[2])
          const items = container && moduleListItems(container)
          const operation = body[i + 1]
          if (!match || !items || !operation || operation.indent <= st.indent ||
              body[i + 2]?.indent > st.indent)
            throw new Unsup(BLOCK_KEYWORDS.for)
          const [, name, module] = match
          if (trace.locals.has(name) || forward.modules.has(name))
            throw new Unsup('The ModuleList loop variable must have its own name.')
          const { target, selfAttr, exprToks } = splitAssign(operation.toks)
          if (selfAttr || !target || exprToks.length !== 4 || exprToks[0].text !== name ||
              exprToks[1].text !== '(' || exprToks[2].text !== target || exprToks[3].text !== ')')
            throw new Unsup('A ModuleList loop must repeatedly assign the current tensor, as in x = layer(x).')
          requireCurrentTensor(sc, trace, target)
          for (const [index, item] of items.entries()) {
            const member = `${module}[${index}]`
            forward.modules.set(member, item)
            lowerForward(sc, {
              k: 'call', fn: member, args: [{ value: { k: 'name', name: target, line: operation.line } }],
              line: operation.line, text: stmtText(code, operation),
            }, trace)
            trace.locals.set(target, forward.layers.length)
          }
          i++
        } else if (Object.hasOwn(BLOCK_KEYWORDS, first.text)) {
          throw new Unsup(BLOCK_KEYWORDS[first.text])
        } else {
          returned = first.text === 'return'
          parse(st, returned)
        }
      } catch (error) {
        if (!(error instanceof Unsup)) throw error
        skip(st, error.reason)
      }
    }
    if (!returned) skip(header, 'Forward must end with a return of the current tensor or a call on it.')
  }
  if (acc.unsupported.length !== originalCount) {
    acc.unverifiedForward = true
    acc.warnings.push(`${acc.name}.forward() is unverified. Layers are listed in __init__ order as a partial preview.`)
    return
  }
  const initLayerWarnings = /^Layer \d+ \(|^nn\.ModuleList:/
  acc.warnings = acc.warnings.filter((w) => !initLayerWarnings.test(w)).concat(forward.warnings)
  reportInventory(acc, trace.calls)
  acc.layers = forward.layers
}
