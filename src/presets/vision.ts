import type { Architecture, LayerInstance } from '@/engine'
import type { Preset, PresetGroup } from './types'
import { CROSS_ENTROPY } from './classic'

const row = (id: string, type: string, params: LayerInstance['params'] = {}): LayerInstance => ({ id, type, params })
const conv = (id: string, out: number, kernel: number, stride = 1, padding = Math.floor(kernel / 2), bias = true) =>
  row(id, 'Conv2d', { out_channels: out, kernel_size: kernel, stride, padding, bias })
const pool = (id: string, kernel = 2, stride = 2, padding = 0, ceil_mode = false) =>
  row(id, 'MaxPool2d', { kernel_size: kernel, stride, padding, ceil_mode })
const avg = (id: string, size = 1) => row(id, 'AdaptiveAvgPool2d', { output_size: size })
const linear = (id: string, out_features: number) => row(id, 'Linear', { out_features })
const dropout = (id: string, p = 0.5) => row(id, 'Dropout', { p })
const relu = (id: string, type = 'ReLU') => row(id, type)
const convNorm = (id: string, out: number, kernel: number, stride = 1, activation = 'ReLU') => [
  conv(`${id}_conv`, out, kernel, stride, Math.floor(kernel / 2), false),
  row(`${id}_bn`, 'BatchNorm2d'),
  relu(`${id}_relu`, activation),
]
const classify = (drop?: number) => [
  avg('avgpool'), row('flatten', 'Flatten'), ...(drop === undefined ? [] : [dropout('dropout', drop)]), linear('fc', 1000),
]

function inception(id: string, c1: number, r3: number, c3: number, r5: number, c5: number, cp: number) {
  return row(id, 'Inception', {
    channels_1x1: c1, reduce_3x3: r3, channels_3x3: c3, reduce_5x5: r5,
    channels_5x5: c5, pool_projection: cp, torchvision_3x3: true,
  })
}

const googlenet = [
  ...convNorm('conv1', 64, 7, 2), pool('maxpool1', 3, 2, 0, true),
  ...convNorm('conv2', 64, 1), ...convNorm('conv3', 192, 3), pool('maxpool2', 3, 2, 0, true),
  inception('inception3a', 64, 96, 128, 16, 32, 32), inception('inception3b', 128, 128, 192, 32, 96, 64),
  pool('maxpool3', 3, 2, 0, true),
  inception('inception4a', 192, 96, 208, 16, 48, 64), inception('inception4b', 160, 112, 224, 24, 64, 64),
  inception('inception4c', 128, 128, 256, 24, 64, 64), inception('inception4d', 112, 144, 288, 32, 64, 64),
  inception('inception4e', 256, 160, 320, 32, 128, 128), pool('maxpool4', 2, 2, 0, true),
  inception('inception5a', 256, 160, 320, 32, 128, 128), inception('inception5b', 384, 192, 384, 48, 128, 128),
  ...classify(0.2),
]

const resnetStem = () => [...convNorm('stem', 64, 7, 2), pool('maxpool', 3, 2, 1)]
function resnetStages(counts: number[], bottleneck: boolean) {
  return counts.flatMap((count, i) => Array.from({ length: count }, (_, j) => row(
    `stage${i + 1}_${j + 1}`, bottleneck ? 'Bottleneck' : 'BasicBlock',
    {
      planes: 64 * 2 ** i, stride: i > 0 && j === 0 ? 2 : 1,
      ...(bottleneck ? { groups: 1, width_per_group: 64 } : {}), se: 0,
    },
  )))
}
const makeResNet = (bottleneck: boolean) => [
  ...resnetStem(), ...resnetStages(bottleneck ? [3, 4, 6, 3] : [2, 2, 2, 2], bottleneck), ...classify(),
]

function efficientNet() {
  // Expansion, output channels, repeats, initial stride, kernel.
  const stages = [[1, 16, 1, 1, 3], [6, 24, 2, 2, 3], [6, 40, 2, 2, 5], [6, 80, 3, 2, 3], [6, 112, 3, 1, 5], [6, 192, 4, 2, 5], [6, 320, 1, 1, 3]]
  return [
    ...convNorm('stem', 32, 3, 2, 'SiLU'),
    ...stages.flatMap(([expansion, out_channels, count, stride, kernel_size], i) =>
      Array.from({ length: count }, (_, j) => row(`stage${i + 1}_${j + 1}`, 'InvertedResidual', {
        expansion, out_channels, stride: j === 0 ? stride : 1, kernel_size, se: 4, activation: 'silu',
      }))),
    ...convNorm('top', 1280, 1, 1, 'SiLU'), ...classify(0.2),
  ]
}

function detector(head: 'rpn' | 'retina') {
  const retina = head === 'retina'
  return [
    ...resnetStem(), ...resnetStages([3], true),
    row('fpn', 'FPN', { resnet50_tail: true, first_level: retina ? 'p3' : 'p2', extra_levels: retina ? 'conv' : 'pool' }),
    ...(retina ? [row('retina_head', 'RetinaNetHead')]
      : [row('rpn', 'RPN', { proposals: 1000 }), row('roi_heads', 'RoIHeads', { proposals: 1000, mask: true })]),
  ]
}

function yolo() {
  let index = 0
  const block = (channels: number, kernel: number, stride = 1) => {
    index++
    return [conv(`conv${index}`, channels, kernel, stride), relu(`relu${index}`, 'LeakyReLU')]
  }
  return [
    ...block(64, 7, 2), pool('pool1'), ...block(192, 3), pool('pool2'),
    ...block(128, 1), ...block(256, 3), ...block(256, 1), ...block(512, 3), pool('pool3'),
    ...Array.from({ length: 4 }, () => [...block(256, 1), ...block(512, 3)]).flat(),
    ...block(512, 1), ...block(1024, 3), pool('pool4'),
    ...Array.from({ length: 2 }, () => [...block(512, 1), ...block(1024, 3)]).flat(),
    ...block(1024, 3), ...block(1024, 3, 2), ...block(1024, 3), ...block(1024, 3),
    row('head', 'YOLOv1Head'),
  ]
}

const classification = 'Classification · CNNs'
const imagenet = [1, 3, 224, 224]
const detectionInput = [1, 3, 800, 800]
function preset(id: string, name: string, group: PresetGroup, description: string, layers: LayerInstance[], input = imagenet, objective = CROSS_ENTROPY): Preset {
  const architecture: Architecture = { version: 1, name, framework: 'pytorch', input, layers }
  return { id, name, group, description, architecture, objective }
}

const tail = (total: string) =>
  `The FPN row also includes the last three stages of ResNet-50, about 23.3M of its ${total} parameters.`
export const visionPresets: Preset[] = [
  preset('googlenet', 'GoogLeNet', classification, 'Each Inception block looks at the image with several filter sizes at once. 1×1 convolutions reduce the channels first, so the network needs only 6.6 million parameters. This version follows torchvision, which uses a 3×3 filter where the paper has 5×5.', googlenet),
  preset('resnet18', 'ResNet-18', classification, 'Each block adds its input to its result, so it only learns a correction. These shortcuts let deep networks train well. When a block changes the size or the number of channels, a 1×1 convolution adapts the shortcut.', makeResNet(false)),
  preset('resnet50', 'ResNet-50', classification, 'A deeper ResNet that stays affordable: in each block, a 1×1 convolution reduces the channels before the expensive 3×3 one, and another expands them again. It has 25.6 million parameters and is the usual starting point for other vision tasks. In a Bottleneck, try groups=32 and width_per_group=4 for ResNeXt-style grouped convolution. In a separate edit, set se=16 to see squeeze-and-excitation gates in Inside.', makeResNet(true)),
  preset('efficientnet-b0', 'EfficientNet-B0', classification, 'Uses the cheap blocks of MobileNetV2 and adds a gate per channel that keeps the useful ones. Its depth and widths were found by an automatic search. It has 5.3 million parameters. Try se=0 and activation=relu6 in one inverted residual block to see a MobileNetV2-style block.', efficientNet()),
  preset('yolov1', 'YOLOv1', 'Detection', 'Finds objects in a single pass, fast enough for video. The image is divided into a 7×7 grid, and each cell predicts two boxes and 20 class scores for the object centred in it. The two linear layers at the end hold 78 % of the parameters.', yolo(), [1, 3, 448, 448],
    '\\lambda_{coord}\\mathcal{L}_{box}+\\mathcal{L}_{obj}+\\lambda_{noobj}\\mathcal{L}_{noobj}+\\mathcal{L}_{class}'),
  preset('retinanet', 'RetinaNet', 'Detection', `Detects objects in one stage, by testing nine reference boxes at every position of several maps. Almost all of them are background, so its focal loss (below) reduces the weight of easy cases: p_t is the probability given to the true class. ${tail('34.1M trainable')}`, detector('retina'), detectionInput,
    '\\mathrm{FL}(p_t)=-\\alpha_t(1-p_t)^\\gamma\\log(p_t)'),
  preset('unet-2015', 'U-Net (2015)', 'Segmentation', 'Gives a class to every pixel, here to outline cells in microscope images. The network shrinks the image to understand it, then enlarges it while reusing the details saved on the way down. Without padding, a 572×572 input gives a 388×388 output.', [
    row('unet', 'UNetClassic'),
  ], [1, 1, 572, 572], '-\\sum_x w(x)\\log p_{y(x)}(x)'),
  preset('mask-rcnn', 'Mask R-CNN', 'Segmentation', `The RPN proposes regions, then the RoI head classifies them, refines their boxes, and predicts a 28×28 mask per class. Set mask=false in RoI Heads and Calculate to get box-only Faster R-CNN (41 808 406 trainable parameters). ${tail('44.5M trainable')}`, detector('rpn'), detectionInput,
    '\\mathcal{L}_{cls}+\\mathcal{L}_{box}+\\mathcal{L}_{mask}+\\mathcal{L}_{RPN}'),
]
