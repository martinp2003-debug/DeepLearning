/** Maintain candidate import results and assemble the selected public result. */

import type { LayerInstance } from '../../types'
import type { Comment, Stmt } from './lexer'
import type { Expr } from './parser'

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

export interface Acc {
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

export function newAcc(name: string): Acc {
  return { name, layers: [], unsupported: [], warnings: [], ids: new Set(), vars: new Map(), modules: new Map(), constants: new Map() }
}

export function uniqueId(acc: Acc, base: string | undefined): string {
  let clean = (base ?? '').replace(/[^\w]+/g, '_').replace(/^_+|_+$/g, '')
  if (!clean) clean = `l${acc.layers.length + 1}`
  let id = clean
  for (let k = 2; acc.ids.has(id); k++) id = `${clean}_${k}`
  acc.ids.add(id)
  return id
}

export function report(acc: Acc, line: number, text: string, reason: string) {
  acc.unsupported.push({ line, text: text.length > 200 ? text.slice(0, 197) + '…' : text, reason })
}

export interface Scope {
  acc: Acc
  globals: Map<string, Expr>
}

export function selectModel(candidates: Acc[], topUnsupported: Unsupported[], comments: Comment[]): PyTorchImport {
  // Pick the model: the last candidate with layers (helper blocks are usually defined first).
  const withLayers = candidates.filter((c) => c.layers.length > 0)
  const chosen = withLayers[withLayers.length - 1] ?? candidates[candidates.length - 1]
  const warnings: string[] = []
  const unsupported: Unsupported[] = []
  let layers: LayerInstance[] = []
  if (!chosen) {
    warnings.push('No nn.Sequential(...) or nn.Module class found in this code.')
  } else {
    layers = chosen.layers
    unsupported.push(...chosen.unsupported)
    warnings.push(...chosen.warnings)
    if (withLayers.length > 1)
      warnings.push(`${withLayers.length} models found: only "${chosen.name}" (the last one) is imported.`)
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
