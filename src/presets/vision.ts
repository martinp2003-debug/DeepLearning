import type { Architecture, LayerInstance } from '@/engine'
import type { Preset, PresetGroup } from './index'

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

const alexnet = [
  conv('conv1', 64, 11, 4, 2), relu('relu1'), pool('pool1', 3),
  conv('conv2', 192, 5), relu('relu2'), pool('pool2', 3),
  conv('conv3', 384, 3), relu('relu3'), conv('conv4', 256, 3), relu('relu4'),
  conv('conv5', 256, 3), relu('relu5'), pool('pool5', 3),
  avg('avgpool', 6), row('flatten', 'Flatten'), dropout('drop1'), linear('fc1', 4096), relu('fc_relu1'),
  dropout('drop2'), linear('fc2', 4096), relu('fc_relu2'), linear('fc', 1000),
]

const vgg16 = [
  ...[64, 128, 256, 512, 512].flatMap((channels, i) => [
    ...Array.from({ length: i < 2 ? 2 : 3 }, (_, j) => [
      conv(`conv${i + 1}_${j + 1}`, channels, 3), relu(`relu${i + 1}_${j + 1}`),
    ]).flat(),
    pool(`pool${i + 1}`),
  ]),
  avg('avgpool', 7), row('flatten', 'Flatten'), linear('fc1', 4096), relu('fc_relu1'), dropout('drop1'),
  linear('fc2', 4096), relu('fc_relu2'), dropout('drop2'), linear('fc', 1000),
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
function resnetStages(counts: number[], bottleneck: boolean, groups = 1, width_per_group = 64, se = 0) {
  return counts.flatMap((count, i) => Array.from({ length: count }, (_, j) => row(
    `stage${i + 1}_${j + 1}`, bottleneck ? 'Bottleneck' : 'BasicBlock',
    {
      planes: 64 * 2 ** i, stride: i > 0 && j === 0 ? 2 : 1,
      ...(bottleneck ? { groups, width_per_group } : {}), se,
    },
  )))
}
const makeResNet = (bottleneck: boolean, groups = 1, width = 64, se = 0) => [
  ...resnetStem(), ...resnetStages(bottleneck ? [3, 4, 6, 3] : [2, 2, 2, 2], bottleneck, groups, width, se), ...classify(),
]

function mobile(efficient: boolean) {
  // Expansion, output channels, repeats, initial stride, kernel.
  const stages = efficient
    ? [[1, 16, 1, 1, 3], [6, 24, 2, 2, 3], [6, 40, 2, 2, 5], [6, 80, 3, 2, 3], [6, 112, 3, 1, 5], [6, 192, 4, 2, 5], [6, 320, 1, 1, 3]]
    : [[1, 16, 1, 1, 3], [6, 24, 2, 2, 3], [6, 32, 3, 2, 3], [6, 64, 4, 2, 3], [6, 96, 3, 1, 3], [6, 160, 3, 2, 3], [6, 320, 1, 1, 3]]
  const activation = efficient ? 'SiLU' : 'ReLU6'
  return [
    ...convNorm('stem', 32, 3, 2, activation),
    ...stages.flatMap(([expansion, out_channels, count, stride, kernel_size], i) =>
      Array.from({ length: count }, (_, j) => row(`stage${i + 1}_${j + 1}`, 'InvertedResidual', {
        expansion, out_channels, stride: j === 0 ? stride : 1, kernel_size, se: efficient ? 4 : 0,
        activation: efficient ? 'silu' : 'relu6',
      }))),
    ...convNorm('top', 1280, 1, 1, activation), ...classify(0.2),
  ]
}

function detector(head: 'rpn' | 'retina', mask = false) {
  const retina = head === 'retina'
  return [
    ...resnetStem(), ...resnetStages([3], true),
    row('fpn', 'FPN', { resnet50_tail: true, first_level: retina ? 'p3' : 'p2', extra_levels: retina ? 'conv' : 'pool' }),
    ...(retina ? [row('retina_head', 'RetinaNetHead')]
      : [row('rpn', 'RPN', { proposals: 1000 }), row('roi_heads', 'RoIHeads', { proposals: 1000, mask })]),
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
function preset(id: string, name: string, group: PresetGroup, description: string, layers: LayerInstance[], input = imagenet, objective?: string): Preset {
  const architecture: Architecture = { version: 1, name, framework: 'pytorch', input, layers }
  return { id, name, group, description, architecture, objective }
}

const tail = (total: string, neck: string) =>
  `The FPN row also contains ResNet-50 stages C3–C5 (13 bottlenecks, about 23.3M of its ${total} parameters), so it counts the backbone as well as the pyramid neck (about ${neck}).`
const proposals = 'Models 1,000 proposals per image. Changing R changes activation shapes. The RoI heads share weights across all proposals.'
export const visionPresets: Preset[] = [
  preset('alexnet', 'AlexNet', classification, 'Torchvision classifier with five convolutional and three fully connected layers.', alexnet),
  preset('vgg16', 'VGG-16', classification, 'Thirteen 3×3 convolutions in five stages and a three-layer classifier.', vgg16),
  preset('googlenet', 'GoogLeNet', classification, 'Inception v1 with auxiliary heads disabled. Matches torchvision’s 3×3 replacement for the original 5×5 branch.', googlenet),
  preset('resnet18', 'ResNet-18', classification, 'Two-convolution residual blocks. Projection shortcuts handle spatial and channel changes.', makeResNet(false)),
  preset('resnet50', 'ResNet-50', classification, 'Bottleneck residual blocks with downsampling on the 3×3 convolution (torchvision v1.5).', makeResNet(true)),
  preset('resnext50-32x4d', 'ResNeXt-50 32×4d', classification, 'The same bottleneck with 32 groups and base width 4.', makeResNet(true, 32, 4)),
  preset('se-resnet50', 'SE-ResNet-50', classification, 'ResNet-50 v1.5 with channel squeeze-and-excitation at reduction ratio 16.', makeResNet(true, 1, 64, 16)),
  preset('mobilenet-v2', 'MobileNetV2', classification, 'Inverted residuals with linear projections, depthwise convolutions and ReLU6.', mobile(false)),
  preset('efficientnet-b0', 'EfficientNet-B0', classification, 'MBConv blocks with SiLU, 3×3 or 5×5 depthwise kernels, and squeeze-and-excitation.', mobile(true)),
  preset('faster-rcnn', 'Faster R-CNN', 'Detection', `ResNet-50 FPN. An RPN scores and refines anchors before RoIAlign, classification and box regression. ${tail('26.6M', '3.3M')} The RPN row carries P2 forward; its 1,000 proposals appear in the Inside view. ${proposals}`, detector('rpn'), detectionInput),
  preset('yolov1', 'YOLOv1', 'Detection', 'The original PASCAL VOC detector maps a 448×448 image to a 7×7 grid with two box predictions and 20 class scores per cell.', yolo(), [1, 3, 448, 448]),
  preset('retinanet', 'RetinaNet', 'Detection', `ResNet-50 FPN with nine anchors per location. Focal loss puts less weight on easy classifications. ${tail('27.2M', '3.9M')}`, detector('retina'), detectionInput,
    '\\mathrm{FL}(p_t)=-\\alpha_t(1-p_t)^\\gamma\\log(p_t)'),
  preset('fpn', 'FPN', 'Detection', 'Standalone pyramid neck. Takes C2 and assumes ResNet-50-shaped C3–C5 taps. Shows lateral and top-down fusion into P2–P6.', [
    row('fpn', 'FPN'),
  ], [1, 256, 200, 200]),
  preset('unet-2015', 'U-Net (2015)', 'Segmentation', 'Valid convolutions and cropped skip concatenations turn a 572×572 tile into 388×388 pixel logits.', [
    row('unet', 'UNetClassic'),
  ], [1, 1, 572, 572]),
  preset('mask-rcnn', 'Mask R-CNN', 'Segmentation', `Faster R-CNN with the per-class mask branch enabled. ${tail('26.6M', '3.3M')} The RPN row carries P2 forward. ${proposals} The diagram applies the mask head to every modeled proposal.`, detector('rpn', true), detectionInput),
]
