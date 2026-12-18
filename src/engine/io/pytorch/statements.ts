/** Read Python statement structure around expressions without parsing their contents. */

import type { Stmt, Tok } from './lexer'
import { CLOSE, OPEN } from './parser'

export const BLOCK_KEYWORDS: Record<string, string> = {
  for: 'Loop `for`: cannot be analysed statically, unroll it by hand.',
  while: 'Loop `while`: cannot be analysed statically.',
  if: 'Conditional `if`: cannot be analysed statically.',
  elif: 'Conditional `elif`: cannot be analysed statically.',
  else: 'Conditional `else`: cannot be analysed statically.',
  with: 'Block `with`: cannot be analysed statically.',
  try: 'Block `try`: cannot be analysed statically.',
}

export function parameters(header: Stmt): Tok[][] | null {
  if (header.toks[2]?.text !== '(') return null
  const args: Tok[][] = []
  let current: Tok[] = []
  let depth = 0
  for (const token of header.toks.slice(3)) {
    if (depth === 0 && token.kind === 'op' && (token.text === ',' || token.text === ')')) {
      if (current.length) args.push(current)
      current = []
      if (token.text === ')') return args
      continue
    }
    if (token.kind === 'op' && OPEN.has(token.text)) depth++
    if (token.kind === 'op' && CLOSE.has(token.text)) depth--
    current.push(token)
  }
  return null
}

export function inlineBody(header: Stmt): Stmt[] {
  let depth = 0
  for (const [i, token] of header.toks.entries()) {
    if (token.kind !== 'op') continue
    if (depth === 0 && token.text === ':') {
      const toks = header.toks.slice(i + 1)
      return toks.length ? [{ toks, indent: header.indent + 1, line: toks[0].line }] : []
    }
    if (OPEN.has(token.text)) depth++
    if (CLOSE.has(token.text)) depth--
  }
  return []
}

/** Parse `[target =] expr` or `[return] expr`; returns the expression and the target name. */
export function splitAssign(toks: Tok[]): { target: string | null; selfAttr: boolean; exprToks: Tok[] } {
  let k = 0
  // annotation `x: T = ...` is rare; handle name[.name] [: ann] =
  let target = ''
  let selfAttr = false
  if (toks[0]?.kind === 'name') {
    let name = toks[0].text
    k = 1
    while (toks[k]?.text === '.' && toks[k + 1]?.kind === 'name') {
      name += '.' + toks[k + 1].text
      k += 2
    }
    if (toks[k]?.text === ':') {
      // skip annotation up to '='
      let d = 0
      let m = k + 1
      for (; m < toks.length; m++) {
        const t = toks[m]
        if (t.kind === 'op' && OPEN.has(t.text)) d++
        else if (t.kind === 'op' && CLOSE.has(t.text)) d--
        else if (t.kind === 'op' && t.text === '=' && d === 0) break
      }
      if (m < toks.length) k = m
    }
    if (toks[k]?.kind === 'op' && toks[k].text === '=') {
      target = name
      if (name.startsWith('self.')) {
        selfAttr = true
        target = name.slice(5)
      }
      return { target, selfAttr, exprToks: toks.slice(k + 1) }
    }
  }
  if (toks[0]?.text === 'return') return { target: null, selfAttr: false, exprToks: toks.slice(1) }
  return { target: null, selfAttr: false, exprToks: toks }
}

export const stmtText = (code: string, st: Stmt) => code.slice(st.toks[0].start, st.toks[st.toks.length - 1].end).replace(/\s+/g, ' ').trim()
