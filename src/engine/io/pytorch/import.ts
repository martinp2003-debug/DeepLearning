/** Pipeline for static PyTorch import. The source is never executed. */

import { collectModels } from './collect'
import { applyForward } from './forward'
import { lex } from './lexer'
import { selectModel, type PyTorchImport } from './model'

export function parsePyTorch(code: string): PyTorchImport {
  const { stmts, comments } = lex(code)
  const { candidates, globalsMap, globalConstants, topUnsupported } = collectModels(code, stmts)
  for (const acc of candidates) applyForward(acc, code, globalsMap, globalConstants)
  return selectModel(candidates, topUnsupported, comments)
}
