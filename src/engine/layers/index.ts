import { registerLayers } from '../registry'
import { convLayers } from './conv'
import { poolingLayers } from './pooling'
import { classicLayers } from './classic'
import { recurrentLayers } from './recurrent'
import { transformerLayers } from './transformer'
import { generativeLayers } from './generative'
import { ditLayers } from './dit'
import { unetLayers } from './unet'
import { visionBlocks } from './vision-blocks'
import { visionDetection } from './vision-detection'
import { visionSegmentation } from './vision-segmentation'

let done = false
/** Idempotent: registers every built-in layer once. */
export function registerBuiltinLayers(): void {
  if (done) return
  done = true
  registerLayers([...convLayers, ...poolingLayers, ...classicLayers, ...recurrentLayers, ...transformerLayers,
    ...generativeLayers, ...ditLayers, ...unetLayers, ...visionBlocks, ...visionDetection, ...visionSegmentation])
}
