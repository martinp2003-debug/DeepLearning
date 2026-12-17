import type { LayerInstance } from '../types'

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

/**
 * Parse simple PyTorch source (nn.Sequential(...) or an __init__ with self.x = nn.Layer(...)).
 * Static text analysis only: never evaluates code.
 */
export function parsePyTorch(_code: string): PyTorchImport {
  return { layers: [], inputHint: null, unsupported: [], warnings: ['not implemented'] }
}
