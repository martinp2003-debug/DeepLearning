import { residualDef } from './vision/residual'
import { invertedResidual } from './vision/inverted-residual'
import { inception } from './vision/inception'

export { residual, RESNET50_STAGES, residualStage } from './vision/residual'

export const visionBlocks = [residualDef(false), residualDef(true), invertedResidual, inception]
