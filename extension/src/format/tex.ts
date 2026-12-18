/** Replace balanced `\cmd{...}` or `\frac{a}{b}` cleanly without regex backtracking bugs. */
function readGroup(s: string, start: number): [content: string, end: number] | null {
  if (s[start] !== '{') return null
  let depth = 0
  for (let i = start; i < s.length; i++) {
    if (s[i] === '{') depth++
    else if (s[i] === '}') {
      depth--
      if (depth === 0) return [s.slice(start + 1, i), i + 1]
    }
  }
  return null
}

function replaceFracs(s: string): string {
  let out = s
  let idx = out.indexOf('\\frac{')
  let guard = 0
  while (idx !== -1 && guard++ < 20) {
    const num = readGroup(out, idx + 5)
    if (!num) break
    const den = readGroup(out, num[1])
    if (!den) break
    const a = replaceFracs(num[0])
    const b = replaceFracs(den[0])
    out = `${out.slice(0, idx)}(${a}) / (${b})${out.slice(den[1])}`
    idx = out.indexOf('\\frac{')
  }
  return out
}

const SYMBOLS: [RegExp, string][] = [
  [/\\left|\\right/g, ''],
  [/\\lfloor/g, '⌊'],
  [/\\rfloor/g, '⌋'],
  [/\\lceil/g, '⌈'],
  [/\\rceil/g, '⌉'],
  [/\\times/g, '×'],
  [/\\cdot/g, '·'],
  [/\\pm/g, '±'],
  [/\\mathbb\{1\}|\\mathbb1|\\mathbb\s*1/g, '𝟙'],
  [/\\approx/g, '≈'],
  [/\\cdots|\\dots|\\ldots/g, '…'],
  [/\\lVert|\\rVert|\\\|/g, '‖'],
  [/\\in\b/g, '∈'],
  [/\\Rightarrow|\\implies/g, '⇒'],
  [/\\leq?/g, '≤'],
  [/\\geq?/g, '≥'],
  [/\\neq/g, '≠'],
  [/\\rightarrow|\\to\b/g, '→'],
  [/\\infty/g, '∞'],
  [/\\sum/g, 'Σ'],
  [/\\prod/g, '∏'],
  [/\\max/g, 'max'],
  [/\\min/g, 'min'],
  [/\\alpha/g, 'α'],
  [/\\beta/g, 'β'],
  [/\\gamma/g, 'γ'],
  [/\\sigma/g, 'σ'],
  [/\\mu/g, 'μ'],
  [/\\varepsilon|\\epsilon/g, 'ε'],
  [/\\theta/g, 'θ'],
  [/\\,|\\;|\\quad|\\ /g, ' '],
  [/\\_/g, '_'],
  [/\\%/g, '%'],
]

/**
 * Convert simple KaTeX/LaTeX strings from the engine's ExplainStep into readable plain text.
 * Keeps the extension 100% free of KaTeX and MV3 CSP-compliant.
 */
export function texToPlain(tex: string): string {
  let s = replaceFracs(tex)
  s = s.replace(/\\(?:text|mathrm|operatorname|mathbf|mathcal|mathit|boldsymbol)\{([^{}]*)\}/g, '$1')
  s = s.replace(/\\sqrt\{([^{}]*)\}/g, '√($1)')
  for (const [re, rep] of SYMBOLS) s = s.replace(re, rep)
  s = s.replace(/\^\{2\}|\^2\b/g, '²')
  const script = (op: string) => (_: string, c: string) => (/^[\p{L}\p{N}]+$/u.test(c) ? `${op}${c}` : `${op}(${c.trim()})`)
  s = s.replace(/_\{([^{}]*)\}/g, script('_')).replace(/\^\{([^{}]*)\}/g, script('^'))
  s = s.replace(/[{}]/g, '')
  return s.replace(/\s+/g, ' ').trim()
}

const RELATION_END = /(?:→|=|≥|≤|⇒|≈|≠|∈)$/

const RELATION_START = /^(?:→|=|≥|≤|⇒|≈|≠|∈)/

/**
 * Join formula / substitution / result with " = ", except where a part already ends
 * (or the next one starts) with a relation, so we never print "→ (16, 10) = (16, 10)".
 */
export function joinSteps(parts: string[]): string {
  let out = ''
  for (const p of parts) {
    if (!out) out = p
    else if (RELATION_END.test(out) || RELATION_START.test(p)) out += ` ${p}`
    else out += ` = ${p}`
  }
  return out
}
