import { fpn } from './vision/feature-pyramid'
import { rpn, roiHeads } from './vision/region-heads'
import { retinaNetHead, yoloV1Head } from './vision/dense-heads'

export const visionDetection = [fpn, rpn, roiHeads, retinaNetHead, yoloV1Head]
