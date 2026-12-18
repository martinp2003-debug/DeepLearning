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
  unverifiedForward?: boolean
  parameterWarnings: string[]
}

export function pytorchImportNotes(parsed: PyTorchImport): string[] | undefined {
  const notes = [...parsed.parameterWarnings]
  if (parsed.unverifiedForward) notes.unshift('Partial import. Forward execution is unverified.')
  return notes.length ? notes : undefined
}

export interface Acc {
  name: string
  explicit?: boolean
  layers: LayerInstance[]
  unsupported: Unsupported[]
  warnings: string[]
  ids: Set<string>
  vars: Map<string, Expr>
  modules: Map<string, Expr>
  inventory: Map<string, LayerInstance[]>
  constants: Map<string, Expr>
  unverifiedForward?: boolean
  parameterWarnings: string[]
  forward?: { header: Stmt; body: Stmt[] }
}

export function newAcc(name: string): Acc {
  return {
    name, layers: [], unsupported: [], warnings: [], ids: new Set(),
    vars: new Map(), modules: new Map(), inventory: new Map(), constants: new Map(), parameterWarnings: [],
  }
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
  // An explicit model takes priority over helper classes, even if it failed to import.
  const withLayers = candidates.filter((c) => c.layers.length > 0)
  const chosen = candidates.filter((c) => c.explicit).at(-1) ?? withLayers.at(-1) ?? candidates.at(-1)
  const warnings: string[] = []
  const unsupported: Unsupported[] = []
  let layers: LayerInstance[] = []
  if (!chosen) {
    warnings.push('No nn.Sequential(...) or nn.Module class found in this code.')
  } else {
    layers = chosen.layers
    unsupported.push(...chosen.unsupported)
    warnings.push(...chosen.warnings, ...chosen.parameterWarnings)
    if (withLayers.length > 1)
      warnings.push(`${withLayers.length} models found: only "${chosen.name}" (the last one) is imported.`)
    if (layers.length === 0) warnings.push('No supported layer was found.')
  }
  unsupported.push(...topUnsupported)
  unsupported.sort((a, b) => a.line - b.line)

  return {
    layers, inputHint: findInputHint(comments), unsupported, warnings,
    unverifiedForward: chosen?.unverifiedForward, parameterWarnings: chosen?.parameterWarnings ?? [],
  }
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
