import type { LayerDef } from './types'

const registry = new Map<string, LayerDef>()

/** Register layer definitions. Duplicate types are a programming error. */
export function registerLayers(defs: LayerDef[]): void {
  for (const def of defs) {
    if (registry.has(def.type)) throw new Error(`Layer type already registered: ${def.type}`)
    registry.set(def.type, def)
  }
}

export function getLayerDef(type: string): LayerDef | undefined {
  return registry.get(type)
}

export function listLayerDefs(): LayerDef[] {
  return [...registry.values()]
}
