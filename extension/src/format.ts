import { fmt, toMB, toMiB } from '@/engine'

/** Integer count formatted with regular space thousands separators (e.g. "1 676 602"). */
export function fmtCount(value: number): string {
  return fmt(value).replaceAll('\u202f', ' ')
}

/**
 * Exact decimal megabytes (1 MB = 10^6 bytes), up to 6 decimals with trailing zeros stripped.
 * For integer byte counts this is exact: 6 706 408 B -> "6.706408 MB".
 */
export function formatMB(bytes: number): string {
  if (!Number.isFinite(bytes)) return String(bytes)
  if (bytes === 0) return '0 MB'
  const mb = toMB(bytes)
  const str = mb.toFixed(6).replace(/\.?0+$/, '')
  return `${str} MB`
}

/**
 * Binary mebibytes (1 MiB = 2^20 bytes), up to 3 decimals with trailing zeros stripped.
 */
export function formatMiB(bytes: number): string {
  if (!Number.isFinite(bytes)) return String(bytes)
  if (bytes === 0) return '0 MiB'
  const mib = toMiB(bytes)
  if (mib > 0 && mib < 0.0005) return '< 0.001 MiB'
  const str = mib.toFixed(3).replace(/\.?0+$/, '')
  return `${str} MiB`
}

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
  s = s.replace(/\\(?:text|mathrm|operatorname|mathbf)\{([^{}]*)\}/g, '$1')
  s = s.replace(/\\sqrt\{([^{}]*)\}/g, '√($1)')
  for (const [re, rep] of SYMBOLS) s = s.replace(re, rep)
  s = s.replace(/\^\{2\}|\^2\b/g, '²')
  s = s.replace(/[{}]/g, '')
  return s.replace(/\s+/g, ' ').trim()
}
