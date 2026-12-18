/** Walk source scopes to collect candidate models, declarations, and deferred forward bodies. */

import { dangerousRoot, dangerReason, stripNn, SUSPICIOUS, visionFactoryReason } from './call-names'
import { addModule, SPECS } from './constructors'
import type { Stmt, Tok } from './lexer'
import { newAcc, report, type Acc, type Scope, type Unsupported } from './model'
import { isConstant, Parser, type Expr } from './parser'
import { BLOCK_KEYWORDS, inlineBody, splitAssign, stmtText } from './statements'
import { Unsup } from './arguments'
import { bindConstructor, readConstructorParameters, type ConstructorParameters } from './constructor-parameters'

interface ClassSource {
  indent: number
  acc: Acc
  constructorParams?: ConstructorParameters
  init: Stmt[]
}

export function collectModels(code: string, stmts: Stmt[]) {
  const globalsMap = new Map<string, Expr>()
  const globalConstants = new Map<string, Expr>()
  const candidates: Acc[] = []
  const topUnsupported: Unsupported[] = []
  const topAcc = newAcc('<module>')

  const classes = new Map<string, ClassSource>()
  const sources: ClassSource[] = []
  const instantiated = new Set<Acc>()
  let cls: ClassSource | null = null
  let initIndent: number | null = null
  let skipIndent: number | null = null
  let skipIsForward = false

  const parse = (toks: Tok[], acc?: Acc) =>
    new Parser(toks, code, (name) =>
      acc?.constants.get(name) ?? acc?.vars.get(name) ?? acc?.modules.get(name) ?? globalConstants.get(name) ?? globalsMap.get(name))

  const scopeFor = (acc: Acc): Scope => ({ acc, globals: globalsMap })

  const isSequentialCall = (e: Expr) =>
    e.k === 'call' && ['Sequential', 'ModuleList'].includes(stripNn(e.fn).cls)

  const isLayerCall = (e: Expr) => {
    if (e.k !== 'call') return false
    const s = stripNn(e.fn)
    return Object.hasOwn(SPECS, s.cls) || s.cls === 'Sequential' || s.cls === 'ModuleList'
  }

  for (const st of stmts) {
    const first = st.toks[0]

    // Close open scopes by indentation.
    if (skipIndent !== null) {
      if (st.indent > skipIndent) {
        const acc = cls?.acc ?? topAcc
        if (skipIsForward && cls) cls.acc.forward?.body.push(st)
        else if (first.text !== 'import' && first.text !== 'from' && st.toks.some((t) => t.kind === 'name' && SUSPICIOUS.has(t.text))) {
          // Suspicious code anywhere in a skipped body.
          const bad = st.toks.find((t) => t.kind === 'name' && SUSPICIOUS.has(t.text))!
          // Only flag calls, not bare identifiers such as variable names.
          const idx = st.toks.indexOf(bad)
          if (st.toks[idx + 1]?.text === '(' || st.toks[idx + 1]?.text === '.') report(acc, st.line, stmtText(code, st), dangerReason(bad.text))
        }
        continue
      }
      skipIndent = null
      skipIsForward = false
    }
    if (initIndent !== null && st.indent <= initIndent) initIndent = null
    if (cls && st.indent <= cls.indent) {
      cls = null
      initIndent = null
    }

    if (first.text === 'import' || first.text === 'from' || first.text === '@' || first.text === 'pass') continue

    if (first.text === 'class' && first.kind === 'name') {
      const name = st.toks[1]?.text ?? '<anonymous>'
      const acc = newAcc(name)
      cls = { indent: st.indent, acc, init: [] }
      classes.set(name, cls)
      sources.push(cls)
      candidates.push(acc)
      const bases = st.toks.slice(2).map((t) => t.text).join('')
      if (!/Module/.test(bases)) acc.warnings.push(`Class ${name} does not inherit from nn.Module: layers are imported anyway.`)
      continue
    }
    if (first.text === 'def' && first.kind === 'name') {
      const fname = st.toks[1]?.text
      if (cls && fname === '__init__') {
        initIndent = st.indent
        cls.constructorParams = readConstructorParameters(st, code, (name) => globalConstants.get(name))
        cls.init = inlineBody(st)
        continue
      }
      skipIndent = st.indent
      skipIsForward = fname === 'forward'
      if (skipIsForward && cls) cls.acc.forward = { header: st, body: inlineBody(st) }
      continue
    }

    if (cls && initIndent !== null && st.indent > initIndent) {
      cls.init.push(st)
      if (first.kind === 'name' && Object.hasOwn(BLOCK_KEYWORDS, first.text)) {
        skipIndent = st.indent
        skipIsForward = false
      }
      continue
    }
    if (cls) continue // class attributes and other statements in the class body

    // Module level (or inside plain functions).
    if (first.kind === 'name' && Object.hasOwn(BLOCK_KEYWORDS, first.text)) continue
    handleTop(st)
  }

  function buildClass(source: ClassSource, acc: Acc, call?: Extract<Expr, { k: 'call' }>) {
    if (call) {
      acc.warnings = [...source.acc.warnings]
      acc.unsupported = [...source.acc.unsupported]
    }
    try {
      acc.constants = bindConstructor(source.acc.name, source.constructorParams, call)
    } catch (error) {
      if (!(error instanceof Unsup) || !call) throw error
      report(acc, call.line, call.text, error.reason)
      return
    }
    acc.forward = source.acc.forward
    for (const st of source.init) handleInit(st, acc)
    for (const [name, module] of acc.modules) {
      const start = acc.layers.length
      addModule(scopeFor(acc), module, { name: name.slice(5) })
      acc.inventory.set(name, acc.layers.slice(start))
    }
  }

  function handleInit(st: Stmt, acc: Acc) {
    const first = st.toks[0]
    const sc = scopeFor(acc)
    if (first.kind === 'name' && Object.hasOwn(BLOCK_KEYWORDS, first.text)) {
      report(acc, st.line, stmtText(code, st), BLOCK_KEYWORDS[first.text])
      return
    }
    if (first.text === 'super' || first.text === 'return' || first.text === 'pass') return
    if (first.kind === 'str') return // docstring
    const { target, selfAttr, exprToks } = splitAssign(st.toks)
    if (exprToks.length === 0) return
    const e = parse(exprToks, acc).parseWhole()
    if (target === null) {
      const danger = st.toks.find((t) => t.kind === 'name' && SUSPICIOUS.has(t.text))
      report(acc, st.line, stmtText(code, st), danger ? dangerReason(danger.text) : 'Statement in __init__ is not an assignment of a layer: ignored.')
      return
    }
    const binding = selfAttr ? `self.${target}` : target
    acc.constants.delete(binding)
    if (!selfAttr) acc.vars.delete(binding)
    if (isConstant(e)) {
      acc.constants.set(binding, e)
      if (selfAttr) acc.modules.delete(binding)
      return
    }
    if (!selfAttr) {
      // local variable: remember layer definitions for later reference
      if (e.k === 'call' && isLayerCall(e)) acc.vars.set(target, e)
      else if (e.k === 'bad') addModule(sc, e, {})
      else if (e.k === 'call') addModule(sc, e, {}) // reports custom/dangerous calls
      return
    }
    const value = e.k === 'name' ? (acc.vars.get(e.name) ?? acc.modules.get(e.name) ?? globalsMap.get(e.name) ?? e) : e
    acc.modules.set(binding, value)
  }

  function handleTop(st: Stmt) {
    const { target, exprToks } = splitAssign(st.toks)
    if (exprToks.length === 0) return
    const danger = exprToks.find((t, i) => t.kind === 'name' && SUSPICIOUS.has(t.text) && (exprToks[i + 1]?.text === '(' || exprToks[i + 1]?.text === '.'))
    const e = parse(exprToks).parseWhole()
    if (e.k === 'bad' && e.reason.includes('parser depth limit')) {
      report(topAcc, e.line, e.text, e.reason)
      return
    }
    if (e.k === 'call' && st.indent === 0) {
      const source = classes.get(e.fn)
      if (source) {
        const acc = newAcc(target ?? source.acc.name)
        acc.explicit = true
        buildClass(source, acc, e)
        instantiated.add(source.acc)
        candidates.push(acc)
        return
      }
    }
    const vision = e.k === 'call' ? visionFactoryReason(e.fn) : undefined
    if (vision) {
      topUnsupported.push({ line: st.line, text: stmtText(code, st).slice(0, 200), reason: vision })
      return
    }
    if (target && st.indent === 0) {
      globalConstants.delete(target)
      globalsMap.delete(target)
      if (isConstant(e)) globalConstants.set(target, e)
    }
    if (isSequentialCall(e)) {
      const acc = newAcc(target ?? 'Sequential')
      acc.explicit = true
      candidates.push(acc)
      addModule(scopeFor(acc), e, {})
      return
    }
    if (e.k === 'call' && target && isLayerCall(e)) {
      globalsMap.set(target, e)
      return
    }
    if (e.k === 'call' && stripNn(e.fn).qualified) {
      addModule(scopeFor(topAcc), e, {})
      return
    }
    if (danger) topUnsupported.push({ line: st.line, text: stmtText(code, st).slice(0, 200), reason: dangerReason(danger.text) })
    else if (e.k === 'bad' && dangerousRoot(e.root)) topUnsupported.push({ line: st.line, text: stmtText(code, st).slice(0, 200), reason: dangerReason(dangerousRoot(e.root)!) })
  }

  for (const source of sources) if (!instantiated.has(source.acc)) buildClass(source, source.acc)
  return {
    candidates: candidates.filter((acc) => !instantiated.has(acc)),
    globalsMap, globalConstants, topUnsupported: [...topUnsupported, ...topAcc.unsupported],
  }
}
