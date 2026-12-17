import type { Architecture } from '../types'

export type ImportResult = { ok: true; architecture: Architecture; warnings: string[] } | { ok: false; errors: string[] }

/** Serialize an architecture as pretty JSON (stable key order). */
export function exportArchitecture(_arch: Architecture): string {
  throw new Error('not implemented')
}

/** Parse and validate JSON text. Never throws. Unknown layer types and invalid params are reported in `errors`. */
export function importArchitecture(_text: string): ImportResult {
  return { ok: false, errors: ['not implemented'] }
}
