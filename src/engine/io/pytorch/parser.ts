/** Parse the supported Python expression syntax and fold static arithmetic. */

import { strValue, type Tok } from './lexer'

interface Arg {
  name?: string
  star?: 1 | 2
  value: Expr
}
export type Expr =
  | { k: 'num'; v: number; int: boolean }
  | { k: 'bool'; v: boolean }
  | { k: 'none' }
  | { k: 'str'; v: string }
  | { k: 'seq'; items: Expr[] }
  | { k: 'name'; name: string; line: number }
  | { k: 'call'; fn: string; args: Arg[]; line: number; text: string; receiver?: Expr }
  | { k: 'lastStep'; receiver: Expr; line: number }
  | { k: 'bad'; reason: string; line: number; text: string; root?: string }

export const OPEN = new Set(['(', '[', '{'])
export const CLOSE = new Set([')', ']', '}'])
const MAX_EXPRESSION_DEPTH = 64
const DEPTH_REASON = 'Expression nesting exceeds the static parser depth limit.'
class ExpressionDepthError extends Error {}

export class Parser {
  pos = 0
  private depth = 0
  constructor(
    readonly toks: Tok[],
    readonly src: string,
    readonly resolveConstant: (name: string) => Expr | undefined = () => undefined,
    readonly forwardInput?: string,
  ) {}

  peek(o = 0): Tok | undefined {
    return this.toks[this.pos + o]
  }
  atOp(t: string, o = 0): boolean {
    const k = this.peek(o)
    return k?.kind === 'op' && k.text === t
  }
  done(): boolean {
    return this.pos >= this.toks.length
  }

  textFrom(startPos: number): string {
    const a = this.toks[startPos]
    const b = this.toks[Math.max(startPos, Math.min(this.pos, this.toks.length) - 1)]
    if (!a) return ''
    return this.src.slice(a.start, b.end).replace(/\s+/g, ' ').trim()
  }

  bad(reason: string, startPos: number, root?: string): Expr {
    const t = this.toks[startPos] ?? this.toks[this.toks.length - 1]
    return { k: 'bad', reason, line: t?.line ?? 1, text: this.textFrom(startPos), root }
  }

  /** Skip tokens until a top-level `,` or an unmatched closing bracket (or the end). */
  recover(): void {
    let d = 0
    while (!this.done()) {
      const t = this.peek()!
      if (t.kind === 'op') {
        if (OPEN.has(t.text)) d++
        else if (CLOSE.has(t.text)) {
          if (d === 0) return
          d--
        } else if (t.text === ',' && d === 0) return
      }
      this.pos++
    }
  }

  /** Parse one expression followed by a delimiter check (`for`, `if`, garbage → bad). */
  parseItem(): Expr {
    const start = this.pos
    let e = this.parseExpr()
    const t = this.peek()
    if (t && !(t.kind === 'op' && (t.text === ',' || CLOSE.has(t.text)))) {
      const reason =
        t.kind === 'name' && (t.text === 'for' || t.text === 'async')
          ? 'Comprehension or generator expression: cannot be analysed statically.'
          : t.kind === 'name' && t.text === 'if'
            ? 'Conditional expression: cannot be analysed statically.'
            : `Unexpected "${t.text}" in expression.`
      this.recover()
      e = this.bad(reason, start, e.k === 'bad' ? e.root : undefined)
    }
    return e
  }

  parseExpr(): Expr {
    return this.parseAdd()
  }

  parseWhole(): Expr {
    try {
    const value = this.parseItem()
      return this.done() ? value : this.bad(`Unexpected "${this.peek()?.text}" in expression.`, 0)
    } catch (error) {
      if (!(error instanceof ExpressionDepthError)) throw error
      return this.bad(DEPTH_REASON, 0)
    }
  }

  private fold(l: Expr, op: string, r: Expr, start: number): Expr {
    if (l.k === 'bad') return l
    if (r.k === 'bad') return r
    if (l.k === 'num' && r.k === 'num') {
      const a = l.v
      const b = r.v
      switch (op) {
        case '+': return { k: 'num', v: a + b, int: l.int && r.int }
        case '-': return { k: 'num', v: a - b, int: l.int && r.int }
        case '*': return { k: 'num', v: a * b, int: l.int && r.int }
        case '//': return b === 0 ? this.bad('Division by zero.', start) : { k: 'num', v: Math.floor(a / b), int: l.int && r.int }
        case '/': return b === 0 ? this.bad('Division by zero.', start) : { k: 'num', v: a / b, int: false }
        case '**': return { k: 'num', v: a ** b, int: l.int && r.int && b >= 0 }
        case '%': return b === 0 ? this.bad('Division by zero.', start) : { k: 'num', v: a - b * Math.floor(a / b), int: l.int && r.int }
      }
    }
    const named = l.k === 'name' ? l.name : r.k === 'name' ? r.name : null
    return this.bad(
      named ? `Arithmetic on the variable "${named}": its value cannot be resolved statically.` : 'Expression cannot be evaluated statically.',
      start,
    )
  }

  parseAdd(): Expr {
    const start = this.pos
    let l = this.parseMul()
    while (this.atOp('+') || this.atOp('-')) {
      const op = this.peek()!.text
      this.pos++
      const r = this.parseMul()
      l = this.fold(l, op, r, start)
    }
    return l
  }

  parseMul(): Expr {
    const start = this.pos
    let l = this.parseUnary()
    while (this.atOp('*') || this.atOp('//') || this.atOp('/') || this.atOp('%')) {
      const op = this.peek()!.text
      this.pos++
      const r = this.parseUnary()
      l = this.fold(l, op, r, start)
    }
    return l
  }

  parseUnary(): Expr {
    if (this.depth >= MAX_EXPRESSION_DEPTH) throw new ExpressionDepthError()
    this.depth++
    try {
      return this.parseUnaryValue()
    } finally {
      this.depth--
    }
  }

  private parseUnaryValue(): Expr {
    const start = this.pos
    if (this.atOp('-') || this.atOp('+')) {
      const neg = this.peek()!.text === '-'
      this.pos++
      const v = this.parseUnary()
      if (v.k === 'num') return { k: 'num', v: neg ? -v.v : v.v, int: v.int }
      if (v.k === 'bad') return v
      return this.bad('Unary operator on a non-numeric value.', start)
    }
    const base = this.parsePrimary()
    if (!this.atOp('**')) return base
    this.pos++
    return this.fold(base, '**', this.parseUnary(), start)
  }

  parsePrimary(): Expr {
    const start = this.pos
    const t = this.peek()
    if (!t) return this.bad('Unexpected end of expression.', Math.max(0, start - 1))
    if (t.kind === 'num') {
      this.pos++
      const txt = t.text.replace(/_/g, '')
      return { k: 'num', v: Number(txt), int: !/[.eE]/.test(txt) }
    }
    if (t.kind === 'str') {
      this.pos++
      while (this.peek()?.kind === 'str') this.pos++ // implicit concatenation
      return { k: 'str', v: strValue(t.text) }
    }
    if (t.kind === 'op') {
      if (t.text === '(' || t.text === '[') {
        const close = t.text === '(' ? ')' : ']'
        this.pos++
        const items: Expr[] = []
        let trailingComma = false
        while (!this.done() && !this.atOp(close)) {
          items.push(this.parseItem())
          trailingComma = false
          if (this.atOp(',')) {
            this.pos++
            trailingComma = true
          } else break
        }
        if (this.atOp(close)) this.pos++
        else {
          this.recover()
          if (this.atOp(close)) this.pos++
          return this.bad('Unbalanced brackets.', start)
        }
        const badItem = items.find((x) => x.k === 'bad')
        if (badItem) return badItem
        // "(x)" is just parenthesis; "(x,)" and "[x]" are sequences.
        if (t.text === '(' && items.length === 1 && !trailingComma) return items[0]
        return { k: 'seq', items }
      }
      if (t.text === '{') {
        this.pos++
        this.recover()
        if (this.atOp('}')) this.pos++
        return this.bad('Dictionary or set literal: not supported.', start)
      }
      this.pos++
      this.recover()
      return this.bad(`Unexpected "${t.text}".`, start)
    }
    // name
    if (t.text === 'lambda') {
      this.pos++
      this.recover()
      return this.bad('Lambda function: cannot be analysed statically.', start)
    }
    this.pos++
    let name = t.text
    while (this.atOp('.') && this.peek(1)?.kind === 'name') {
      name += '.' + this.peek(1)!.text
      this.pos += 2
    }
    if (name === 'True' || name === 'False') return { k: 'bool', v: name === 'True' }
    if (name === 'None') return { k: 'none' }
    if (this.forwardInput && name.endsWith('.shape') && this.atOp('[') &&
      this.peek(1)?.kind === 'num' && this.peek(1)?.text === '0' && this.atOp(']', 2)) {
      this.pos += 3
      return { k: 'call', fn: `${name.slice(0, -6)}.size`, args: [{ value: { k: 'num', v: 0, int: true } }], line: t.line, text: this.textFrom(start) }
    }
    if (this.forwardInput && this.atOp('[') && this.peek(1)?.kind === 'num' &&
      /^\d+$/.test(this.peek(1)!.text) && this.atOp(']', 2) && this.atOp('(', 3)) {
      name += `[${this.peek(1)!.text}]`
      this.pos += 3
    }
    let expr: Expr
    if (this.atOp('(')) {
      expr = this.parseCall(name, start)
    } else {
      expr = this.resolveConstant(name) ?? { k: 'name', name, line: t.line }
    }
    if (this.forwardInput) {
      let chainLength = 0
      while (this.atOp('.') && this.peek(1)?.kind === 'name' && this.atOp('(', 2)) {
        if (++chainLength > MAX_EXPRESSION_DEPTH) throw new ExpressionDepthError()
        const method = this.peek(1)!.text
        this.pos += 2
        const call = this.parseCall(method, start)
        if (call.k !== 'call') return call
        expr = { ...call, receiver: expr }
      }
      if (['[', ':', ',', '-', '1', ',', ':', ']'].every((op, i) => this.peek(i)?.text === op)) {
        this.pos += 8
        return { k: 'lastStep', receiver: expr, line: t.line }
      }
    }
    // Postfix: chained calls (`a(...).b(...)`), subscripts, attribute access after a call.
    if (this.atOp('(') || this.atOp('[') || (expr.k === 'call' && this.atOp('.'))) {
      while (this.atOp('(') || this.atOp('[') || this.atOp('.')) {
        const o = this.peek()!.text
        this.pos++
        if (o === '.') {
          if (this.peek()?.kind === 'name') this.pos++
          continue
        }
        let d = 1
        while (!this.done() && d > 0) {
          const k = this.peek()!
          if (k.kind === 'op') {
            if (OPEN.has(k.text)) d++
            else if (CLOSE.has(k.text)) d--
          }
          this.pos++
        }
      }
      return this.bad('Chained call, subscript or attribute access on a call result: cannot be analysed statically.', start, name)
    }
    return expr
  }

  parseCall(fn: string, start: number): Expr {
    const line = this.toks[start].line
    this.pos++ // (
    const args: Arg[] = []
    let closed = false
    while (!this.done()) {
      if (this.atOp(')')) {
        closed = true
        this.pos++
        break
      }
      const argStart = this.pos
      let star: 1 | 2 | undefined
      if (this.atOp('*')) {
        star = 1
        this.pos++
      } else if (this.atOp('**')) {
        star = 2
        this.pos++
      }
      let name: string | undefined
      if (!star && this.peek()?.kind === 'name' && this.atOp('=', 1)) {
        name = this.peek()!.text
        this.pos += 2
      }
      let value: Expr
      try {
        value = this.parseItem()
      } catch (error) {
        if (!(error instanceof ExpressionDepthError) || this.depth !== 1) throw error
        // Restart recovery at the argument boundary to skip all of its nested brackets.
        this.pos = argStart
        this.recover()
        value = this.bad(DEPTH_REASON, argStart)
      }
      args.push({ name, star, value })
      if (this.atOp(',')) this.pos++
      else if (!this.atOp(')')) {
        this.recover()
        if (this.pos === argStart) this.pos++
      }
    }
    const text = this.textFrom(start)
    if (!closed) return this.bad('Unbalanced parenthesis.', start, fn)
    return { k: 'call', fn, args, line, text }
  }
}

/* --------------------------------------------------------- layer mapping */

export function isConstant(e: Expr): boolean {
  return e.k === 'num' || e.k === 'bool' || e.k === 'str' || e.k === 'none' ||
    (e.k === 'seq' && e.items.every(isConstant))
}
