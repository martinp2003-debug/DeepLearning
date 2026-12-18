/** Walk source scopes to collect candidate models, declarations, and deferred forward bodies. */

import { dangerousRoot, dangerReason, stripNn, SUSPICIOUS, visionFactoryReason } from './call-names'
import { addModule, SPECS } from './constructors'
import type { Stmt, Tok } from './lexer'
import { newAcc, report, type Acc, type Scope, type Unsupported } from './model'
import { isConstant, Parser, type Expr } from './parser'
import { BLOCK_KEYWORDS, inlineBody, parameters, splitAssign, stmtText } from './statements'

export function collectModels(code: string, stmts: Stmt[]) {
  const globalsMap = new Map<string, Expr>()
  const globalConstants = new Map<string, Expr>()
  const candidates: Acc[] = []
  const topUnsupported: Unsupported[] = []
  const topAcc = newAcc('<module>')

  let cls: { indent: number; acc: Acc } | null = null
  let initIndent: number | null = null
  let skipIndent: number | null = null
  let skipIsForward = false

  const parse = (toks: Tok[], acc?: Acc) =>
    new Parser(toks, code, (name) => acc?.constants.get(name) ?? globalConstants.get(name))

  const scopeFor = (acc: Acc): Scope => ({ acc, globals: globalsMap })

  const isSequentialCall = (e: Expr) =>
    e.k === 'call' && ['Sequential', 'ModuleList'].includes(stripNn(e.fn).cls)

  const isLayerCall = (e: Expr) => {
    if (e.k !== 'call') return false
    const s = stripNn(e.fn)
    return s.cls in SPECS || s.cls === 'Sequential' || s.cls === 'ModuleList'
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
      cls = { indent: st.indent, acc }
      candidates.push(acc)
      const bases = st.toks.slice(2).map((t) => t.text).join('')
      if (!/Module/.test(bases)) acc.warnings.push(`Class ${name} does not inherit from nn.Module: layers are imported anyway.`)
      continue
    }
    if (first.text === 'def' && first.kind === 'name') {
      const fname = st.toks[1]?.text
      if (cls && fname === '__init__') {
        initIndent = st.indent
        for (const arg of parameters(st)?.slice(1) ?? []) {
          if (arg[0]?.kind !== 'name') continue
          const equal = arg.findIndex((t) => t.kind === 'op' && t.text === '=')
          const name = arg[0].text
          const value = equal < 0 ? undefined : parse(arg.slice(equal + 1)).parseWhole()
          cls.acc.constants.set(name, value && isConstant(value) ? value : {
            k: 'bad', line: st.line, text: name,
            reason: `Constructor parameter "${name}" needs a static literal or arithmetic default.`,
          })
        }
        continue
      }
      skipIndent = st.indent
      skipIsForward = fname === 'forward'
      if (skipIsForward && cls) cls.acc.forward = { header: st, body: inlineBody(st) }
      continue
    }

    if (cls && initIndent !== null && st.indent > initIndent) {
      handleInit(st, cls.acc)
      continue
    }
    if (cls) continue // class attributes and other statements in the class body

    // Module level (or inside plain functions).
    if (first.kind === 'name' && BLOCK_KEYWORDS[first.text]) continue
    handleTop(st)
  }

  function handleInit(st: Stmt, acc: Acc) {
    const first = st.toks[0]
    const sc = scopeFor(acc)
    if (first.kind === 'name' && BLOCK_KEYWORDS[first.text]) {
      report(acc, st.line, stmtText(code, st), BLOCK_KEYWORDS[first.text])
      skipIndent = st.indent
      skipIsForward = false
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
    if (isConstant(e)) {
      acc.constants.set(selfAttr ? `self.${target}` : target, e)
      if (selfAttr) acc.modules.delete(`self.${target}`)
      return
    }
    if (!selfAttr) {
      // local variable: remember layer definitions for later reference
      if (e.k === 'call' && isLayerCall(e)) acc.vars.set(target, e)
      else if (e.k === 'bad') addModule(sc, e, {})
      else if (e.k === 'call') addModule(sc, e, {}) // reports custom/dangerous calls
      return
    }
    if (e.k === 'name' && !(acc.vars.get(e.name) ?? globalsMap.get(e.name))) {
      report(acc, st.line, stmtText(code, st), `Attribute "${target}" is assigned a non-layer value "${e.name}": not analysed.`)
      return
    }
    acc.modules.set(`self.${target}`, e.k === 'name' ? (acc.vars.get(e.name) ?? globalsMap.get(e.name) ?? e) : e)
    addModule(sc, e, { name: target })
  }

  function handleTop(st: Stmt) {
    const { target, exprToks } = splitAssign(st.toks)
    if (exprToks.length === 0) return
    const danger = exprToks.find((t, i) => t.kind === 'name' && SUSPICIOUS.has(t.text) && (exprToks[i + 1]?.text === '(' || exprToks[i + 1]?.text === '.'))
    const e = parse(exprToks).parseWhole()
    const vision = e.k === 'call' ? visionFactoryReason(e.fn) : undefined
    if (vision) {
      topUnsupported.push({ line: st.line, text: stmtText(code, st).slice(0, 200), reason: vision })
      return
    }
    if (target && st.indent === 0) {
      globalConstants.delete(target)
      if (isConstant(e)) globalConstants.set(target, e)
    }
    if (isSequentialCall(e)) {
      const acc = newAcc(target ?? 'Sequential')
      candidates.push(acc)
      addModule(scopeFor(acc), e, {})
      return
    }
    if (e.k === 'call' && target && isLayerCall(e)) {
      globalsMap.set(target, e)
      return
    }
    if (danger) topUnsupported.push({ line: st.line, text: stmtText(code, st).slice(0, 200), reason: dangerReason(danger.text) })
    else if (e.k === 'bad' && dangerousRoot(e.root)) topUnsupported.push({ line: st.line, text: stmtText(code, st).slice(0, 200), reason: dangerReason(dangerousRoot(e.root)!) })
  }

  return { candidates, globalsMap, globalConstants, topUnsupported }
}
