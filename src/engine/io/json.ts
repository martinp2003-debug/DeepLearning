import { readImportNotes, readInputConstraints } from '../architecture-metadata'
import { getLayerDef } from '../registry'
import { parseParams } from '../params'
import type { Architecture, Framework, LayerInstance, ParamValue } from '../types'

export type ImportResult = { ok: true; architecture: Architecture; warnings: string[] } | { ok: false; errors: string[] }

/** Every layer type id of docs/layer-catalog.md (frozen contract). */
export const KNOWN_LAYER_TYPES: readonly string[] = [
  'Conv1d', 'Conv2d', 'Conv3d', 'ConvTranspose2d',
  'MaxPool1d', 'MaxPool2d', 'MaxPool3d',
  'AvgPool1d', 'AvgPool2d', 'AvgPool3d',
  'AdaptiveAvgPool1d', 'AdaptiveAvgPool2d', 'AdaptiveAvgPool3d',
  'Linear', 'Flatten', 'Reshape', 'Dropout',
  'ReLU', 'ReLU6', 'Sigmoid', 'Tanh', 'GELU', 'SiLU', 'LeakyReLU', 'Softmax', 'Identity',
  'BatchNorm1d', 'BatchNorm2d', 'BatchNorm3d', 'LayerNorm', 'GroupNorm', 'InstanceNorm2d', 'Upsample',
  'RNN', 'LSTM', 'GRU',
  'Embedding', 'PositionalEncoding', 'MultiheadAttention', 'FeedForward', 'TransformerEncoder', 'TransformerDecoder', 'Transformer',
  'VAEBottleneck', 'VectorQuantizer', 'ModulatedConv2d', 'StyleBlock',
  'PatchEmbed', 'DiTConditioning', 'DiTBlock', 'DiTFinalLayer', 'UNet2D', 'ControlNet',
  'BasicBlock', 'Bottleneck', 'InvertedResidual', 'Inception', 'FPN', 'RPN', 'RoIHeads',
  'RetinaNetHead', 'YOLOv1Head', 'UNetClassic',
]

/** Serialize an architecture as pretty JSON (stable key order). */
export function exportArchitecture(arch: Architecture): string {
  const doc: Record<string, unknown> = { version: 1 }
  if (arch.name !== undefined) doc.name = arch.name
  doc.framework = arch.framework
  doc.input = arch.input
  if (arch.importNotes?.length) doc.importNotes = arch.importNotes
  doc.layers = arch.layers.map((l) => ({ id: l.id, type: l.type, params: l.params, inputConstraints: l.inputConstraints }))
  return JSON.stringify(doc, null, 2)
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function isParamValue(v: unknown): v is ParamValue {
  if (typeof v === 'number') return Number.isFinite(v)
  if (typeof v === 'boolean' || typeof v === 'string') return true
  return Array.isArray(v) && v.every((x) => typeof x === 'number' && Number.isFinite(x))
}

/** Parse and validate JSON text. Never throws. Unknown layer types and invalid params are reported in `errors`. */
export function importArchitecture(text: string): ImportResult {
  let doc: unknown
  try {
    doc = JSON.parse(text)
  } catch (e) {
    return { ok: false, errors: [`Invalid JSON: ${e instanceof Error ? e.message : String(e)}`] }
  }
  if (!isRecord(doc)) return { ok: false, errors: ['The document must be a JSON object.'] }

  const errors: string[] = []
  const warnings: string[] = []

  if (doc.version !== 1) errors.push(`Unsupported "version": expected 1, got ${JSON.stringify(doc.version) ?? 'nothing'}.`)
  if (doc.framework !== 'pytorch' && doc.framework !== 'keras')
    errors.push('"framework" must be "pytorch" or "keras".')
  if (doc.name !== undefined && typeof doc.name !== 'string') errors.push('"name" must be a string.')

  const importNotes = readImportNotes(doc.importNotes)
  if (doc.importNotes !== undefined && !importNotes) errors.push('"importNotes" must be an array of strings.')

  let input: number[] = []
  if (!Array.isArray(doc.input) || doc.input.length === 0) {
    errors.push('"input" must be a non-empty array of integers ≥ 1.')
  } else if (!doc.input.every((v) => typeof v === 'number' && Number.isSafeInteger(v) && v >= 1)) {
    errors.push('"input" must contain only integers ≥ 1.')
  } else {
    input = doc.input as number[]
  }

  const layers: LayerInstance[] = []
  if (!Array.isArray(doc.layers)) {
    errors.push('"layers" must be an array.')
  } else {
    const used = new Set<string>()
    let counter = 0
    const freshId = () => {
      do counter++
      while (used.has(`l${counter}`))
      return `l${counter}`
    }
    // Reserve the ids that will be kept so that regenerated ids never collide with them.
    const seen = new Set<string>()
    for (const raw of doc.layers) {
      if (isRecord(raw) && typeof raw.id === 'string' && raw.id !== '' && !seen.has(raw.id)) {
        seen.add(raw.id)
        used.add(raw.id)
      }
    }
    const kept = new Set<string>()
    doc.layers.forEach((raw, i) => {
      const where = `Layer ${i + 1}`
      if (!isRecord(raw)) {
        errors.push(`${where}: must be an object.`)
        return
      }
      if (typeof raw.type !== 'string') {
        errors.push(`${where}: "type" must be a string.`)
        return
      }
      const type = raw.type
      let rawParams: Record<string, unknown> = {}
      if (raw.params !== undefined) {
        if (!isRecord(raw.params)) {
          errors.push(`${where} (${type}): "params" must be an object.`)
          return
        }
        rawParams = raw.params
      } else {
        warnings.push(`${where} (${type}): "params" missing, defaults used.`)
      }

      let id: string
      if (typeof raw.id === 'string' && raw.id !== '' && !kept.has(raw.id)) {
        id = raw.id
      } else {
        id = freshId()
        warnings.push(`${where} (${type}): ${raw.id === undefined ? 'missing' : 'invalid or duplicate'} id, regenerated as "${id}".`)
      }
      kept.add(id)
      used.add(id)

      if (!KNOWN_LAYER_TYPES.includes(type)) {
        errors.push(`${where}: unknown layer type "${type}".`)
        return
      }
      const bad = Object.entries(rawParams).filter(([, v]) => !isParamValue(v))
      if (bad.length > 0) {
        errors.push(`${where} (${type}): invalid value for ${bad.map(([k]) => `"${k}"`).join(', ')}.`)
        return
      }
      let params = rawParams as Record<string, ParamValue>
      const def = getLayerDef(type)
      if (def) {
        const parsed = parseParams(def, params)
        const msgs = Object.values(parsed.errors)
        if (msgs.length > 0) {
          errors.push(...msgs.map((m) => `${where} (${type}): ${m}`))
          return
        }
        const unknown = Object.keys(params).filter((k) => !def.params.some((p) => p.key === k))
        if (unknown.length > 0) warnings.push(`${where} (${type}): unknown parameter(s) ignored: ${unknown.join(', ')}.`)
        params = parsed.params
      }
      const inputConstraints = readInputConstraints(raw.inputConstraints)
      if (raw.inputConstraints !== undefined && !inputConstraints) {
        errors.push(`${where} (${type}): invalid input constraints.`)
        return
      }
      layers.push({ id, type, params, ...(inputConstraints ? { inputConstraints } : {}) })
    })
  }

  if (errors.length > 0) return { ok: false, errors }
  const architecture: Architecture = {
    version: 1,
    ...(typeof doc.name === 'string' ? { name: doc.name } : {}),
    framework: doc.framework as Framework,
    input,
    ...(importNotes?.length ? { importNotes } : {}),
    layers,
  }
  return { ok: true, architecture, warnings }
}
