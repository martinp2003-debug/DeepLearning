/** Public API of the engine. The UI imports only from here. */
import { registerBuiltinLayers } from './layers'

registerBuiltinLayers()

export * from './types'
export * from './memory'
export * from './params'
export { runArchitecture } from './run'
export { getLayerDef, listLayerDefs } from './registry'
export { fmt, shapeStr } from './tex'
export { exportArchitecture, importArchitecture, type ImportResult } from './io/json'
export { parsePyTorch, pytorchImportNotes, type PyTorchImport, type Unsupported } from './io/pytorch'
export { graphParamTotal, internalsParamTotal, nodeParamTotal, ownedTensorCounts } from './internals'
export { readImportNotes, readInputConstraints } from './architecture-metadata'
