import type { LayerInstance, ParamValue } from '../types'

export interface Unsupported {
  line: number
  text: string
  reason: string
}

export interface PyTorchImport {
  layers: LayerInstance[]
  /** Input shape if it can be guessed (e.g. from a comment `# input: (16, 3, 128, 128)`), else null. */
  inputHint: number[] | null
  unsupported: Unsupported[]
  warnings: string[]
}

/*
 * Static PyTorch importer. The source is tokenized by hand and parsed into a tiny
 * expression tree. Nothing is ever evaluated (no eval, no Function, no dynamic import).
 */

/* ------------------------------------------------------------------ lexer */

type TokKind = 'name' | 'num' | 'str' | 'op'
interface Tok {
  kind: TokKind
  text: string
  line: number
  start: number
  end: number
}
interface Stmt {
  toks: Tok[]
  indent: number
  line: number
}
interface Comment {
  line: number
  text: string
}

const MULTI_OPS = ['**=', '//=', '**', '//', '==', '!=', '<=', '>=', '->', '+=', '-=', '*=', '/=', ':=', '<<', '>>']
const NUM_RE = /^(?:\d[\d_]*\.?[\d_]*(?:[eE][+-]?\d+)?|\.\d[\d_]*(?:[eE][+-]?\d+)?)/
const NAME_START = /[\p{L}_]/u
const NAME_PART = /[\p{L}\p{N}_]/u

function lex(src: string): { stmts: Stmt[]; comments: Comment[] } {
  const stmts: Stmt[] = []
  const comments: Comment[] = []
  const n = src.length
  let i = 0
  let line = 1
  let lineStart = 0
  let depth = 0
  let cur: Tok[] = []
  let curIndent = 0
  let forcedIndent: number | null = null

  const flush = () => {
    if (cur.length) stmts.push({ toks: cur, indent: curIndent, line: cur[0].line })
    cur = []
  }
  const push = (kind: TokKind, text: string, start: number, end: number, ln: number) => {
    if (cur.length === 0) {
      curIndent = forcedIndent ?? start - lineStart
      forcedIndent = null
    }
    cur.push({ kind, text, line: ln, start, end })
  }
  const readString = (start: number, quotePos: number) => {
    const q = src[quotePos]
    const triple = src.startsWith(q.repeat(3), quotePos)
    const startLine = line
    const indent = forcedIndent ?? start - lineStart
    let j = quotePos + (triple ? 3 : 1)
    for (; j < n; j++) {
      const c = src[j]
      if (c === '\\') {
        if (src[j + 1] === '\n') {
          line++
          lineStart = j + 2
        }
        j++
        continue
      }
      if (c === '\n') {
        if (!triple) break // unterminated single-line string
        line++
        lineStart = j + 1
        continue
      }
      if (triple ? src.startsWith(q.repeat(3), j) : c === q) {
        j += triple ? 3 : 1
        if (!cur.length) forcedIndent = indent
        push('str', src.slice(start, j), start, j, startLine)
        i = j
        return
      }
    }
    if (!cur.length) forcedIndent = indent
    push('str', src.slice(start, j), start, j, startLine)
    i = j
  }

  while (i < n) {
    const c = src[i]
    if (c === '\n') {
      i++
      line++
      lineStart = i
      if (depth === 0) flush()
      continue
    }
    if (c === ' ' || c === '\t' || c === '\r' || c === '\f') {
      i++
      continue
    }
    if (c === '\\' && (src[i + 1] === '\n' || (src[i + 1] === '\r' && src[i + 2] === '\n'))) {
      i += src[i + 1] === '\n' ? 2 : 3
      line++
      lineStart = i
      continue
    }
    if (c === '#') {
      let j = i
      while (j < n && src[j] !== '\n') j++
      comments.push({ line, text: src.slice(i + 1, j) })
      i = j
      continue
    }
    if (c === '"' || c === "'") {
      readString(i, i)
      continue
    }
    if (/\d/.test(c) || (c === '.' && /\d/.test(src[i + 1] ?? ''))) {
      const m = NUM_RE.exec(src.slice(i, i + 64))
      const text = m ? m[0] : c
      push('num', text, i, i + text.length, line)
      i += text.length
      continue
    }
    if (NAME_START.test(c)) {
      let j = i + 1
      while (j < n && NAME_PART.test(src[j])) j++
      const word = src.slice(i, j)
      if (/^[rRbBfFuU]{1,2}$/.test(word) && (src[j] === '"' || src[j] === "'")) {
        readString(i, j)
        continue
      }
      push('name', word, i, j, line)
      i = j
      continue
    }
    if (c === '(' || c === '[' || c === '{') depth++
    else if (c === ')' || c === ']' || c === '}') depth = Math.max(0, depth - 1)
    if (c === ';' && depth === 0) {
      forcedIndent = cur.length ? curIndent : null
      flush()
      i++
      continue
    }
    const multi = MULTI_OPS.find((op) => src.startsWith(op, i))
    const text = multi ?? c
    push('op', text, i, i + text.length, line)
    i += text.length
  }
  flush()
  return { stmts, comments }
}

function strValue(raw: string): string {
  const m = /^[a-zA-Z]*('''|"""|'|")([\s\S]*)$/.exec(raw)
  if (!m) return raw
  const q = m[1]
  const body = m[2]
  return body.endsWith(q) ? body.slice(0, body.length - q.length) : body
}

/* ----------------------------------------------------------------- parser */

interface Arg {
  name?: string
  star?: 1 | 2
  value: Expr
}
type Expr =
  | { k: 'num'; v: number; int: boolean }
  | { k: 'bool'; v: boolean }
  | { k: 'none' }
  | { k: 'str'; v: string }
  | { k: 'seq'; items: Expr[] }
  | { k: 'name'; name: string; line: number }
  | { k: 'call'; fn: string; args: Arg[]; line: number; text: string }
  | { k: 'bad'; reason: string; line: number; text: string; root?: string }

const OPEN = new Set(['(', '[', '{'])
const CLOSE = new Set([')', ']', '}'])

class Parser {
  pos = 0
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
    const value = this.parseItem()
    return this.done() ? value : this.bad(`Unexpected "${this.peek()?.text}" in expression.`, 0)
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
    if (this.forwardInput && name === `${this.forwardInput}.shape` && this.atOp('[') &&
      this.peek(1)?.kind === 'num' && this.peek(1)?.text === '0' && this.atOp(']', 2)) {
      this.pos += 3
      return { k: 'call', fn: `${this.forwardInput}.size`, args: [{ value: { k: 'num', v: 0, int: true } }], line: t.line, text: this.textFrom(start) }
    }
    let expr: Expr
    if (this.atOp('(')) {
      expr = this.parseCall(name, start)
    } else {
      expr = this.resolveConstant(name) ?? { k: 'name', name, line: t.line }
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
      const value = this.parseItem()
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

class Unsup extends Error {
  constructor(readonly reason: string) {
    super(reason)
  }
}

function fmtExpr(e: Expr): string {
  switch (e.k) {
    case 'num': return String(e.v)
    case 'bool': return e.v ? 'True' : 'False'
    case 'none': return 'None'
    case 'str': return JSON.stringify(e.v)
    case 'seq': return `(${e.items.map(fmtExpr).join(', ')})`
    case 'name': return e.name
    case 'call': return e.text
    case 'bad': return e.text
  }
}

/** Bound arguments of one layer call, with typed accessors that raise `Unsup` on misuse. */
class Args {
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

interface BuildCtx {
  warn(msg: string): void
  /** Resolve the first argument of nn.TransformerEncoder/Decoder to a layer call. */
  resolveLayer(e: Expr | undefined, expected: string): { args: Args; ctx: BuildCtx }
}

interface Spec {
  type: string
  sig: string[]
  /** Arguments that are inferred by the app: reported in a warning, never stored. */
  declared?: string[]
  /** Arguments without any effect on shapes/param counts. */
  ignore?: string[]
  build(a: Args, ctx: BuildCtx): Record<string, ParamValue>
}

function put(p: Record<string, ParamValue>, k: string, v: ParamValue | undefined) {
  if (v !== undefined) p[k] = v
}

function convSpec(n: 1 | 2 | 3): Spec {
  return {
    type: `Conv${n}d`,
    sig: ['in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'dilation', 'groups', 'bias', 'padding_mode'],
    declared: ['in_channels'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      p.out_channels = a.int('out_channels', true)!
      p.kernel_size = a.ints('kernel_size', true)!
      put(p, 'stride', a.ints('stride'))
      const pad = a.raw('padding')
      if (pad?.k === 'str') {
        if (pad.v === 'valid') p.padding = 0
        else if (pad.v === 'same')
          throw new Unsup('padding="same" is not supported: enter an integer padding instead (for stride 1: p = d·(k−1)/2).')
        else throw new Unsup(`Unknown padding mode "${pad.v}".`)
      } else put(p, 'padding', a.ints('padding'))
      put(p, 'dilation', a.ints('dilation'))
      put(p, 'groups', a.int('groups'))
      put(p, 'bias', a.bool('bias'))
      const mode = a.str('padding_mode')
      if (mode && mode !== 'zeros') ctx.warn(`padding_mode="${mode}" is ignored (shapes are identical to zero padding).`)
      return p
    },
  }
}

function poolSpec(kind: 'Max' | 'Avg', n: 1 | 2 | 3): Spec {
  const max = kind === 'Max'
  return {
    type: `${kind}Pool${n}d`,
    sig: max
      ? ['kernel_size', 'stride', 'padding', 'dilation', 'return_indices', 'ceil_mode']
      : ['kernel_size', 'stride', 'padding', 'ceil_mode', 'count_include_pad', 'divisor_override'],
    ignore: ['divisor_override'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      p.kernel_size = a.ints('kernel_size', true)!
      // PyTorch: stride defaults to kernel_size (the catalog default is 2, so always be explicit).
      p.stride = a.ints('stride') ?? p.kernel_size
      put(p, 'padding', a.ints('padding'))
      if (max) put(p, 'dilation', a.ints('dilation'))
      put(p, 'ceil_mode', a.bool('ceil_mode'))
      if (!max) put(p, 'count_include_pad', a.bool('count_include_pad'))
      if (max && a.bool('return_indices')) ctx.warn('return_indices=True returns a tuple: only the pooled output is modelled.')
      return p
    },
  }
}

function adaptiveSpec(n: 1 | 2 | 3): Spec {
  return {
    type: `AdaptiveAvgPool${n}d`,
    sig: ['output_size'],
    build(a) {
      const e = a.raw('output_size')
      if (e?.k === 'seq' && e.items.some((i) => i.k === 'none')) throw new Unsup('output_size containing None is not supported.')
      return { output_size: a.ints('output_size', true)! }
    },
  }
}

/** BatchNorm and InstanceNorm share their signature (their defaults differ and live in the layer catalog). */
function bnSpec(n: 1 | 2 | 3, type = `BatchNorm${n}d`): Spec {
  return {
    type,
    sig: ['num_features', 'eps', 'momentum', 'affine', 'track_running_stats'],
    declared: ['num_features'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      put(p, 'eps', a.float('eps'))
      if (a.raw('momentum')?.k === 'none') ctx.warn('momentum=None (cumulative average) is not modelled; default used.')
      else put(p, 'momentum', a.float('momentum'))
      put(p, 'affine', a.bool('affine'))
      put(p, 'track_running_stats', a.bool('track_running_stats'))
      return p
    },
  }
}

function dropoutSpec(name: string): Spec {
  return {
    type: 'Dropout',
    sig: ['p', 'inplace'],
    ignore: ['inplace'],
    build(a, ctx) {
      if (name !== 'Dropout') ctx.warn(`${name} is imported as Dropout (same output shape, no parameters).`)
      const p: Record<string, ParamValue> = {}
      put(p, 'p', a.float('p'))
      return p
    },
  }
}

function simple(type: string, sig: string[] = ['inplace'], ignore: string[] = ['inplace']): Spec {
  return { type, sig, ignore, build: () => ({}) }
}

function rnnSpec(type: 'RNN' | 'LSTM' | 'GRU'): Spec {
  const sig =
    type === 'RNN'
      ? ['input_size', 'hidden_size', 'num_layers', 'nonlinearity', 'bias', 'batch_first', 'dropout', 'bidirectional']
      : type === 'LSTM'
        ? ['input_size', 'hidden_size', 'num_layers', 'bias', 'batch_first', 'dropout', 'bidirectional', 'proj_size']
        : ['input_size', 'hidden_size', 'num_layers', 'bias', 'batch_first', 'dropout', 'bidirectional']
  return {
    type,
    sig,
    declared: ['input_size'],
    ignore: ['dropout'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      p.hidden_size = a.int('hidden_size', true)!
      put(p, 'num_layers', a.int('num_layers'))
      put(p, 'bidirectional', a.bool('bidirectional'))
      put(p, 'bias', a.bool('bias'))
      if (type === 'LSTM') put(p, 'proj_size', a.int('proj_size'))
      if (type === 'RNN') {
        const nl = a.str('nonlinearity')
        if (nl !== undefined && nl !== 'tanh' && nl !== 'relu') throw new Unsup(`Unknown nonlinearity "${nl}".`)
        put(p, 'nonlinearity', nl)
      }
      if (a.bool('batch_first') !== true)
        ctx.warn('batch_first is not True: the app assumes batch_first=True, input (N, L, F).')
      ctx.warn('return_sequences defaults to true. Set it to false to model out[:, -1, :].')
      return p
    },
  }
}

function activationParam(a: Args): ParamValue | undefined {
  const e = a.raw('activation')
  if (e === undefined) return undefined
  const name = e.k === 'str' ? e.v : e.k === 'name' ? e.name.split('.').pop()! : null
  if (name === 'relu' || name === 'gelu') return name
  throw new Unsup(`Unsupported activation ${fmtExpr(e)} (only "relu" and "gelu").`)
}

function encoderLayerParams(a: Args, ctx: BuildCtx, decoder: boolean): Record<string, ParamValue> {
  const p: Record<string, ParamValue> = { num_layers: 1 }
  p.nhead = a.int('nhead', true)!
  put(p, 'dim_feedforward', a.int('dim_feedforward'))
  put(p, 'dropout', a.float('dropout'))
  put(p, 'activation', activationParam(a))
  put(p, 'norm_first', a.bool('norm_first'))
  if (a.bool('batch_first') !== true) ctx.warn('batch_first is not True: the app assumes batch_first=True, input (N, L, E).')
  if (decoder) ctx.warn('Decoder cross-attention memory is assumed to have the same dimension E as the input.')
  return p
}

function transformerLayerSpec(decoder: boolean): Spec {
  return {
    type: decoder ? 'TransformerDecoder' : 'TransformerEncoder',
    sig: ['d_model', 'nhead', 'dim_feedforward', 'dropout', 'activation', 'layer_norm_eps', 'batch_first', 'norm_first', 'bias'],
    declared: ['d_model'],
    ignore: ['layer_norm_eps', 'bias'],
    build: (a, ctx) => encoderLayerParams(a, ctx, decoder),
  }
}

function transformerStackSpec(decoder: boolean): Spec {
  const layerCls = decoder ? 'TransformerDecoderLayer' : 'TransformerEncoderLayer'
  return {
    type: decoder ? 'TransformerDecoder' : 'TransformerEncoder',
    sig: decoder ? [`${decoder ? 'decoder' : 'encoder'}_layer`, 'num_layers', 'norm'] : ['encoder_layer', 'num_layers', 'norm', 'enable_nested_tensor', 'mask_check'],
    ignore: ['enable_nested_tensor', 'mask_check'],
    build(a, ctx) {
      const inner = ctx.resolveLayer(a.raw(decoder ? 'decoder_layer' : 'encoder_layer'), layerCls)
      const spec = transformerLayerSpec(decoder)
      const bound = inner.args
      const p = spec.build(bound, inner.ctx)
      p.num_layers = a.int('num_layers', true)!
      if (a.raw('norm') !== undefined && a.raw('norm')!.k !== 'none') ctx.warn('The final `norm` module is ignored.')
      // Surface the inner layer's "declared" args through the outer context.
      for (const d of spec.declared ?? []) {
        const e = bound.raw(d)
        if (e) ctx.warn(`${d} declared = ${fmtExpr(e)} (ignored: inferred from the input shape).`)
      }
      return p
    },
  }
}

/** scale_factor of nn.Upsample: PyTorch accepts floats such as 2.0, the app only whole factors. */
function integerScale(a: Args): number | number[] {
  const e = a.raw('scale_factor')
  const bad = () => new Unsup(`Argument "scale_factor" must be a whole number, or one per dimension${e ? ` (got ${fmtExpr(e)})` : ''}.`)
  const whole = (x: Expr): number => {
    if (x.k !== 'num' || !Number.isInteger(x.v)) throw bad()
    return x.v
  }
  if (e === undefined || e.k === 'none') throw bad()
  return e.k === 'seq' ? e.items.map(whole) : whole(e)
}

function upsamplingSpec(mode: 'nearest' | 'bilinear'): Spec {
  return {
    type: 'Upsample',
    sig: ['size', 'scale_factor'],
    build(a) {
      const size = a.raw('size')
      if (size !== undefined && size.k !== 'none') throw new Unsup('A fixed output "size" is not supported: use scale_factor.')
      return { scale_factor: integerScale(a), mode }
    },
  }
}

/** Standard torch.nn classes without an equivalent layer: say why, and what to use. */
const KNOWN_UNSUPPORTED: Record<string, string> = {
  InstanceNorm1d: 'only the 2D variant exists in the app.',
  InstanceNorm3d: 'only the 2D variant exists in the app.',
  PixelShuffle: 'sub-pixel upsampling is not in the app: use Upsample or ConvTranspose2d.',
  ConvTranspose1d: 'only the 2D variant exists in the app.',
  ConvTranspose3d: 'only the 2D variant exists in the app.',
}

/** Classes of generative code bases that the app models as one layer of its own. */
const GENERATIVE_HINTS: Record<string, string> = {
  UNet2DModel: 'UNet2D',
  UNet2DConditionModel: 'UNet2D',
  ControlNetModel: 'ControlNet',
  DiTBlock: 'DiTBlock',
  PatchEmbed: 'PatchEmbed',
  FinalLayer: 'DiTFinalLayer',
  VectorQuantizer: 'VectorQuantizer',
  SynthesisLayer: 'StyleBlock',
  ToRGBLayer: 'ModulatedConv2d',
}

const SPECS: Record<string, Spec> = {
  Conv1d: convSpec(1),
  Conv2d: convSpec(2),
  Conv3d: convSpec(3),
  ConvTranspose2d: {
    type: 'ConvTranspose2d',
    sig: ['in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'output_padding', 'groups', 'bias', 'dilation', 'padding_mode'],
    declared: ['in_channels'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      p.out_channels = a.int('out_channels', true)!
      p.kernel_size = a.ints('kernel_size', true)!
      for (const k of ['stride', 'padding', 'output_padding', 'dilation']) put(p, k, a.ints(k))
      put(p, 'groups', a.int('groups'))
      put(p, 'bias', a.bool('bias'))
      const mode = a.str('padding_mode')
      if (mode && mode !== 'zeros') ctx.warn(`padding_mode="${mode}" is ignored.`)
      return p
    },
  },
  MaxPool1d: poolSpec('Max', 1),
  MaxPool2d: poolSpec('Max', 2),
  MaxPool3d: poolSpec('Max', 3),
  AvgPool1d: poolSpec('Avg', 1),
  AvgPool2d: poolSpec('Avg', 2),
  AvgPool3d: poolSpec('Avg', 3),
  AdaptiveAvgPool1d: adaptiveSpec(1),
  AdaptiveAvgPool2d: adaptiveSpec(2),
  AdaptiveAvgPool3d: adaptiveSpec(3),
  Linear: {
    type: 'Linear',
    sig: ['in_features', 'out_features', 'bias'],
    declared: ['in_features'],
    build(a) {
      const p: Record<string, ParamValue> = { out_features: a.int('out_features', true)! }
      put(p, 'bias', a.bool('bias'))
      return p
    },
  },
  Flatten: {
    type: 'Flatten',
    sig: ['start_dim', 'end_dim'],
    build(a) {
      const p: Record<string, ParamValue> = {}
      put(p, 'start_dim', a.int('start_dim'))
      put(p, 'end_dim', a.int('end_dim'))
      return p
    },
  },
  Unflatten: {
    type: 'Reshape',
    sig: ['dim', 'unflattened_size'],
    build(a, ctx) {
      const dim = a.int('dim', true)!
      if (dim !== 1) throw new Unsup(`Only dim = 1 can be imported (got ${dim}): the app's Reshape layer rebuilds every dimension after the batch.`)
      const size = a.ints('unflattened_size', true)!
      ctx.warn('imported as Reshape, which is the same for a (N, F) input.')
      return { shape: size }
    },
  },
  Upsample: {
    type: 'Upsample',
    sig: ['size', 'scale_factor', 'mode', 'align_corners', 'recompute_scale_factor'],
    ignore: ['align_corners', 'recompute_scale_factor'],
    build(a) {
      const size = a.raw('size')
      if (size !== undefined && size.k !== 'none') throw new Unsup('A fixed output "size" is not supported: use scale_factor.')
      const p: Record<string, ParamValue> = { scale_factor: integerScale(a) }
      const mode = a.str('mode')
      if (mode !== undefined && mode !== 'nearest' && mode !== 'bilinear') throw new Unsup(`mode="${mode}" is not supported (only "nearest" and "bilinear").`)
      put(p, 'mode', mode)
      return p
    },
  },
  UpsamplingNearest2d: upsamplingSpec('nearest'),
  UpsamplingBilinear2d: upsamplingSpec('bilinear'),
  GroupNorm: {
    type: 'GroupNorm',
    sig: ['num_groups', 'num_channels', 'eps', 'affine'],
    declared: ['num_channels'],
    build(a) {
      const p: Record<string, ParamValue> = { num_groups: a.int('num_groups', true)! }
      put(p, 'eps', a.float('eps'))
      put(p, 'affine', a.bool('affine'))
      return p
    },
  },
  InstanceNorm2d: bnSpec(2, 'InstanceNorm2d'),
  SiLU: simple('SiLU'),
  Identity: { type: 'Identity', sig: [], build: () => ({}) },
  Dropout: dropoutSpec('Dropout'),
  Dropout1d: dropoutSpec('Dropout1d'),
  Dropout2d: dropoutSpec('Dropout2d'),
  Dropout3d: dropoutSpec('Dropout3d'),
  ReLU: simple('ReLU'),
  ReLU6: simple('ReLU6'),
  Sigmoid: simple('Sigmoid', []),
  Tanh: simple('Tanh', []),
  GELU: simple('GELU', ['approximate'], ['approximate']),
  LeakyReLU: {
    type: 'LeakyReLU',
    sig: ['negative_slope', 'inplace'],
    ignore: ['inplace'],
    build(a) {
      const p: Record<string, ParamValue> = {}
      put(p, 'negative_slope', a.float('negative_slope'))
      return p
    },
  },
  Softmax: {
    type: 'Softmax',
    sig: ['dim'],
    build(a) {
      const p: Record<string, ParamValue> = {}
      put(p, 'dim', a.int('dim'))
      return p
    },
  },
  BatchNorm1d: bnSpec(1),
  BatchNorm2d: bnSpec(2),
  BatchNorm3d: bnSpec(3),
  LayerNorm: {
    type: 'LayerNorm',
    sig: ['normalized_shape', 'eps', 'elementwise_affine', 'bias'],
    ignore: ['eps'],
    build(a, ctx) {
      const e = a.raw('normalized_shape')
      if (e === undefined) throw new Unsup('Required argument "normalized_shape" is missing.')
      const shape = a.ints('normalized_shape', true)!
      const dims = Array.isArray(shape) ? shape.length : 1
      ctx.warn(`normalized_shape declared = ${fmtExpr(e)} (ignored: normalized_dims = ${dims}, sizes inferred from the input).`)
      const p: Record<string, ParamValue> = { normalized_dims: dims }
      put(p, 'elementwise_affine', a.bool('elementwise_affine'))
      put(p, 'bias', a.bool('bias'))
      return p
    },
  },
  RNN: rnnSpec('RNN'),
  LSTM: rnnSpec('LSTM'),
  GRU: rnnSpec('GRU'),
  Embedding: {
    type: 'Embedding',
    sig: ['num_embeddings', 'embedding_dim', 'padding_idx', 'max_norm', 'norm_type', 'scale_grad_by_freq', 'sparse'],
    ignore: ['padding_idx', 'max_norm', 'norm_type', 'scale_grad_by_freq', 'sparse'],
    build: (a) => ({ num_embeddings: a.int('num_embeddings', true)!, embedding_dim: a.int('embedding_dim', true)! }),
  },
  MultiheadAttention: {
    type: 'MultiheadAttention',
    sig: ['embed_dim', 'num_heads', 'dropout', 'bias', 'add_bias_kv', 'add_zero_attn', 'kdim', 'vdim', 'batch_first'],
    declared: ['embed_dim'],
    ignore: ['dropout'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = { num_heads: a.int('num_heads', true)! }
      put(p, 'bias', a.bool('bias'))
      if (a.bool('batch_first') !== true) ctx.warn('batch_first is not True: the app assumes batch_first=True, input (N, L, E).')
      if (a.bool('add_bias_kv') || a.bool('add_zero_attn') || a.has('kdim') || a.has('vdim'))
        ctx.warn('add_bias_kv / add_zero_attn / kdim / vdim are not modelled.')
      return p
    },
  },
  TransformerEncoderLayer: transformerLayerSpec(false),
  TransformerDecoderLayer: transformerLayerSpec(true),
  TransformerEncoder: transformerStackSpec(false),
  TransformerDecoder: transformerStackSpec(true),
  Transformer: {
    type: 'Transformer',
    sig: [
      'd_model', 'nhead', 'num_encoder_layers', 'num_decoder_layers', 'dim_feedforward', 'dropout', 'activation',
      'custom_encoder', 'custom_decoder', 'layer_norm_eps', 'batch_first', 'norm_first', 'bias',
    ],
    declared: ['d_model'],
    ignore: ['layer_norm_eps'],
    build(a, ctx) {
      for (const k of ['custom_encoder', 'custom_decoder']) {
        const e = a.raw(k)
        if (e !== undefined && e.k !== 'none') throw new Unsup(`Argument "${k}" is not supported.`)
      }
      const p: Record<string, ParamValue> = {}
      for (const k of ['nhead', 'num_encoder_layers', 'num_decoder_layers', 'dim_feedforward']) put(p, k, a.int(k))
      put(p, 'dropout', a.float('dropout'))
      put(p, 'activation', activationParam(a))
      put(p, 'norm_first', a.bool('norm_first'))
      put(p, 'bias', a.bool('bias'))
      if (a.bool('batch_first') !== true) ctx.warn('batch_first is not True: the app assumes batch_first=True, input (N, S, E).')
      ctx.warn('the target length is not in the constructor: tgt_len = 0 means T = S. Set tgt_len if your target sequence has another length.')
      return p
    },
  },
}

const SUSPICIOUS = new Set([
  '__import__', 'eval', 'exec', 'compile', 'open', 'os', 'subprocess', 'system', 'popen', 'globals', 'locals',
  'getattr', 'setattr', 'importlib', 'builtins', 'breakpoint', 'sys', 'shutil', 'pickle',
])

function dangerousRoot(name: string | undefined): string | null {
  if (!name) return null
  const parts = name.split('.')
  return parts.find((p) => SUSPICIOUS.has(p)) ?? null
}
const dangerReason = (n: string) => `Potentially dangerous call "${n}": ignored, this code is never executed.`

function stripNn(fn: string): { cls: string; qualified: boolean } {
  for (const pre of ['torch.nn.modules.', 'torch.nn.', 'nn.']) {
    if (fn.startsWith(pre)) return { cls: fn.slice(pre.length), qualified: true }
  }
  return { cls: fn, qualified: false }
}

const VISION_FACTORIES: Record<string, string> = {
  alexnet: 'AlexNet', vgg16: 'VGG-16', googlenet: 'GoogLeNet', resnet18: 'ResNet-18',
  resnet50: 'ResNet-50', resnext50_32x4d: 'ResNeXt-50 32×4d', mobilenet_v2: 'MobileNetV2',
  efficientnet_b0: 'EfficientNet-B0', fasterrcnn_resnet50_fpn: 'Faster R-CNN',
  retinanet_resnet50_fpn: 'RetinaNet', maskrcnn_resnet50_fpn: 'Mask R-CNN',
}

function visionFactoryReason(fn: string) {
  const name = fn.match(/^(?:torchvision\.)?models\.(?:detection\.)?(\w+)$/)?.[1]
  if (!name || !Object.hasOwn(VISION_FACTORIES, name)) return
  return `Torchvision factory "${fn}" builds a complete model whose defaults and internal graph cannot be read from the pasted call. Load the ${VISION_FACTORIES[name]} preset from Presets.`
}

/* ----------------------------------------------------------- model builder */

interface Acc {
  name: string
  layers: LayerInstance[]
  unsupported: Unsupported[]
  warnings: string[]
  ids: Set<string>
  vars: Map<string, Expr>
  modules: Map<string, Expr>
  constants: Map<string, Expr>
  forward?: { header: Stmt; body: Stmt[] }
}

function newAcc(name: string): Acc {
  return { name, layers: [], unsupported: [], warnings: [], ids: new Set(), vars: new Map(), modules: new Map(), constants: new Map() }
}

function uniqueId(acc: Acc, base: string | undefined): string {
  let clean = (base ?? '').replace(/[^\w]+/g, '_').replace(/^_+|_+$/g, '')
  if (!clean) clean = `l${acc.layers.length + 1}`
  let id = clean
  for (let k = 2; acc.ids.has(id); k++) id = `${clean}_${k}`
  acc.ids.add(id)
  return id
}

function report(acc: Acc, line: number, text: string, reason: string) {
  acc.unsupported.push({ line, text: text.length > 200 ? text.slice(0, 197) + '…' : text, reason })
}

interface Scope {
  acc: Acc
  globals: Map<string, Expr>
}

interface NameCtx {
  /** Base for generated ids (attribute or OrderedDict key). */
  name?: string
  /** Prefix for unnamed items of a container. */
  prefix?: string
}

function addModule(sc: Scope, e: Expr, nc: NameCtx): void {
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

function bindArgs(call: Extract<Expr, { k: 'call' }>, spec: Spec, cls: string): Args {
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

/* -------------------------------------------------------------- statements */

const BLOCK_KEYWORDS: Record<string, string> = {
  for: 'Loop `for`: cannot be analysed statically, unroll it by hand.',
  while: 'Loop `while`: cannot be analysed statically.',
  if: 'Conditional `if`: cannot be analysed statically.',
  elif: 'Conditional `elif`: cannot be analysed statically.',
  else: 'Conditional `else`: cannot be analysed statically.',
  with: 'Block `with`: cannot be analysed statically.',
  try: 'Block `try`: cannot be analysed statically.',
}

function parameters(header: Stmt): Tok[][] | null {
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

function inlineBody(header: Stmt): Stmt[] {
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

function isConstant(e: Expr): boolean {
  return e.k === 'num' || e.k === 'bool' || e.k === 'str' || e.k === 'none' ||
    (e.k === 'seq' && e.items.every(isConstant))
}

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

interface Candidate {
  acc: Acc
}

export function parsePyTorch(code: string): PyTorchImport {
  const { stmts, comments } = lex(code)
  const globalsMap = new Map<string, Expr>()
  const globalConstants = new Map<string, Expr>()
  const candidates: Candidate[] = []
  const topUnsupported: Unsupported[] = []
  const topAcc = newAcc('<module>')

  let cls: { indent: number; acc: Acc } | null = null
  let initIndent: number | null = null
  let skipIndent: number | null = null
  let skipIsForward = false

  const stmtText = (st: Stmt) => code.slice(st.toks[0].start, st.toks[st.toks.length - 1].end).replace(/\s+/g, ' ').trim()
  const parse = (toks: Tok[], acc?: Acc, input?: string) =>
    new Parser(toks, code, (name) => name === input ? undefined : acc?.constants.get(name) ?? globalConstants.get(name), input)

  const scopeFor = (acc: Acc): Scope => ({ acc, globals: globalsMap })

  /** Parse `[target =] expr` or `[return] expr`; returns the expression and the target name. */
  const splitAssign = (toks: Tok[]): { target: string | null; selfAttr: boolean; exprToks: Tok[] } => {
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
          if (st.toks[idx + 1]?.text === '(' || st.toks[idx + 1]?.text === '.') report(acc, st.line, stmtText(st), dangerReason(bad.text))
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
      candidates.push({ acc })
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
      report(acc, st.line, stmtText(st), BLOCK_KEYWORDS[first.text])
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
      report(acc, st.line, stmtText(st), danger ? dangerReason(danger.text) : 'Statement in __init__ is not an assignment of a layer: ignored.')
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
      report(acc, st.line, stmtText(st), `Attribute "${target}" is assigned a non-layer value "${e.name}": not analysed.`)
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
      topUnsupported.push({ line: st.line, text: stmtText(st).slice(0, 200), reason: vision })
      return
    }
    if (target && st.indent === 0) {
      globalConstants.delete(target)
      if (isConstant(e)) globalConstants.set(target, e)
    }
    if (isSequentialCall(e)) {
      const acc = newAcc(target ?? 'Sequential')
      candidates.push({ acc })
      addModule(scopeFor(acc), e, {})
      return
    }
    if (e.k === 'call' && target && isLayerCall(e)) {
      globalsMap.set(target, e)
      return
    }
    if (danger) topUnsupported.push({ line: st.line, text: stmtText(st).slice(0, 200), reason: dangerReason(danger.text) })
    else if (e.k === 'bad' && dangerousRoot(e.root)) topUnsupported.push({ line: st.line, text: stmtText(st).slice(0, 200), reason: dangerReason(dangerousRoot(e.root)!) })
  }

  function applyForward(acc: Acc) {
    if (!acc.forward) return
    const { header, body } = acc.forward
    const signature = parameters(header)
    const param = signature?.[1]
    const input = param?.[0]?.text
    const forward = newAcc(acc.name)
    forward.modules = acc.modules
    forward.vars = acc.vars
    const sc = scopeFor(forward)
    const skip = (st: Stmt, reason: string) => report(acc, st.line, stmtText(st), reason)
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
          const expr = parse(assign.exprToks, undefined, input).parseWhole()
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

  for (const { acc } of candidates) applyForward(acc)
  // Pick the model: the last candidate with layers (helper blocks are usually defined first).
  const withLayers = candidates.filter((c) => c.acc.layers.length > 0)
  const chosen = withLayers[withLayers.length - 1] ?? candidates[candidates.length - 1]
  const warnings: string[] = []
  const unsupported: Unsupported[] = []
  let layers: LayerInstance[] = []
  if (!chosen) {
    warnings.push('No nn.Sequential(...) or nn.Module class found in this code.')
  } else {
    layers = chosen.acc.layers
    unsupported.push(...chosen.acc.unsupported)
    warnings.push(...chosen.acc.warnings)
    if (withLayers.length > 1)
      warnings.push(`${withLayers.length} models found: only "${chosen.acc.name}" (the last one) is imported.`)
    if (layers.length === 0) warnings.push('No supported layer was found.')
  }
  unsupported.push(...topUnsupported)
  unsupported.sort((a, b) => a.line - b.line)

  return { layers, inputHint: findInputHint(comments), unsupported, warnings }
}

const HINT_RE = /^\s*input(?:\s*shape)?\s*[:=]?\s*(.+?)\s*$/i
const HINT_DIMS = /^\d+(?:\s*[,x×*]\s*\d+)+$/

function findInputHint(comments: Comment[]): number[] | null {
  for (const c of comments) {
    const m = HINT_RE.exec(c.text)
    if (!m) continue
    const text = m[1]
    const wrapped = (text.startsWith('(') && text.endsWith(')')) || (text.startsWith('[') && text.endsWith(']'))
    const dims = wrapped ? text.slice(1, -1).trim() : text
    if (!HINT_DIMS.test(dims)) continue
    const nums = dims.split(/\s*[,x×*]\s*/).map(Number)
    if (nums.every((v) => Number.isSafeInteger(v) && v >= 1)) return nums
  }
  return null
}
