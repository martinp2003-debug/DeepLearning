/** Tokenize Python source into logical statements and comments with source locations. */

type TokKind = 'name' | 'num' | 'str' | 'op'
export interface Tok {
  kind: TokKind
  text: string
  line: number
  start: number
  end: number
}
export interface Stmt {
  toks: Tok[]
  indent: number
  line: number
}
export interface Comment {
  line: number
  text: string
}

const MULTI_OPS = ['**=', '//=', '**', '//', '==', '!=', '<=', '>=', '->', '+=', '-=', '*=', '/=', ':=', '<<', '>>']
const NUM_RE = /^(?:\d[\d_]*\.?[\d_]*(?:[eE][+-]?\d+)?|\.\d[\d_]*(?:[eE][+-]?\d+)?)/
const NAME_START = /[\p{L}_]/u
const NAME_PART = /[\p{L}\p{N}_]/u

export function lex(src: string): { stmts: Stmt[]; comments: Comment[] } {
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

export function strValue(raw: string): string {
  const m = /^[a-zA-Z]*('''|"""|'|")([\s\S]*)$/.exec(raw)
  if (!m) return raw
  const q = m[1]
  const body = m[2]
  return body.endsWith(q) ? body.slice(0, body.length - q.length) : body
}
