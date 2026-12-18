import type { ExampleStep, Grid, Visual, WorkedExample } from './types'
import { conv, kernels, luminance, randomVector, relu, resize, softmax } from './synth'
import { cellImage, confidence, detections, dogImage, dogMaps, instanceMask, proposals, roiCrop, semanticMask, streetImage } from './vision.synth'

let dog: Grid[] | undefined
const dogInput: WorkedExample['input'] = {
  kind: 'image',
  description: 'One RGB image of a dog. Follow how the network turns fur, outlines, and facial features into class scores.',
  visual: () => ({ kind: 'image', channels: dog ??= dogImage(), caption: '224 × 224 RGB input · reduced illustration' }),
}

function dogScores(): Visual {
  const labels = ['golden retriever', 'Labrador', 'cocker spaniel', 'Irish setter', 'tabby cat']
  const scores = softmax([5.6, 4.3, 3.5, 2.4, 1.6, ...Array<number>(995).fill(-6)])
  return { kind: 'probs', items: labels.map((label, i) => ({ label, p: scores[i] })), caption: 'Illustrative top scores among 1,000 classes' }
}

function classifier(presetId: string, title: string, steps: ExampleStep[]): WorkedExample {
  return {
    presetId, title, input: dogInput,
    steps: [...steps, {
      layerId: 'fc',
      text: 'The classifier combines all the features into 1,000 scores. The plotted softmax gives the highest probability to golden retriever.',
      visual: dogScores,
    }],
    output: 'One score per ImageNet class for the whole image.',
  }
}

function feature(
  layerId: string,
  text: string,
  size: number,
  channels: number,
  flavor: 'features' | 'residual' | 'inception' | 'depthwise' = 'features',
  caption = 'Selected feature maps',
): ExampleStep {
  return { layerId, text, visual: () => dogMaps(size, channels, flavor, caption) }
}

function hidden(layerId: string, text: string): ExampleStep {
  return { layerId, text, visual: () => ({ kind: 'vector', values: randomVector(4096, 130, true), caption: '4,096 hidden values' }) }
}

function squeeze(layerId: string, channels: number, reduction: number, text: string): ExampleStep {
  return {
    layerId, text,
    part: 'Channel gates',
    shape: [1, channels, 1, 1],
    visual: () => {
      const weights = randomVector(channels, 563).map((v, i) => 1 / (1 + Math.exp(-v - 0.6 * Math.sin(i / 11))))
      return { kind: 'vector', values: weights, caption: `${channels} channel gates · squeeze to ${reduction} values first` }
    },
  }
}

const streetInput = (size: number): WorkedExample['input'] => ({
  kind: 'image',
  description: 'One street scene with a car in the foreground and a person to its right.',
  visual: () => ({ kind: 'image', channels: streetImage(), caption: `${size} × ${size} RGB input · reduced illustration` }),
})

function streetFeatures(size: number) {
  const luma = resize(luminance(streetImage()), size, size)
  return [relu(conv(luma, kernels.edgeX)), relu(conv(luma, kernels.edgeY)), conv(luma, kernels.blur)]
}

function pyramidStep(retina = false): ExampleStep {
  const levels = retina ? [100, 50, 25, 13, 7] : [200, 100, 50, 25, 13]
  return {
    layerId: 'fpn',
    text: 'The top-down path sends coarse context to finer maps. Lateral connections supply the local detail needed to find the smaller person as well as the larger car.',
    visual: () => ({ kind: 'maps', maps: levels.map((size) => streetFeatures(Math.min(size, 80))[2]), total: levels.length,
      caption: `One map per level · ${retina ? 'P3–P7' : 'P2–P6'}` }),
  }
}

const rpnSteps: ExampleStep[] = [
  {
    layerId: 'rpn', part: 'Objectness', shape: [1, 3, 200, 200],
    text: 'Each template gets an objectness score. The brightest locations correspond to anchors near the car and person.',
    visual: () => ({ kind: 'image', channels: [confidence(64)], caption: 'One objectness channel on P2 · reduced preview' }),
  },
  {
    layerId: 'rpn', part: 'Proposals', shape: [1, 1000, 4],
    text: 'Box deltas adjust each template to fit a nearby object. Ranking and suppression pick the proposal boxes passed to the next stage.',
    visual: proposals,
  },
]

const boxStep: ExampleStep = {
  layerId: 'roi_heads', part: 'Box head',
  text: 'RoIAlign samples a 7×7 crop for each proposal. The box head gives each region class scores and refines its coordinates.',
  visual: detections,
}

export const examples: WorkedExample[] = [
  classifier('alexnet', 'How does AlexNet see the dog?', [
    feature('conv1', 'Large 11×11 filters jump four pixels at a time. Some respond to the muzzle or ear outline, leaving a 55×55 map.', 55, 64),
    feature('pool5', 'Successive filters and max pools leave coarse 6×6 maps. Strong responses around the face survive the downsampling.', 6, 256),
    hidden('fc1', 'Flattening gathers all 256×6×6 responses into one vector. The first dense layer mixes them into 4,096 features.'),
  ]),
  classifier('vgg16', 'Build up a dog from 3×3 filters', [
    feature('conv1_1', 'The first 3×3 filters highlight local changes in the fur and along the ears. Padding preserves the initial grid.', 224, 64),
    feature('pool5', 'Repeated stacks of small filters combine local cues. Five pools reduce the 224×224 grid to 7×7.', 7, 512),
    hidden('fc1', 'The dense layer reads features from all 49 positions together. Their arrangement now lives in a learned vector.'),
  ]),
  classifier('googlenet', 'Look at the dog at several scales', [
    feature('conv1_conv', 'A 7×7 stem filter and stride 2 give a coarser view where the ears and snout are already distinct.', 112, 64),
    feature('inception3a', 'Four branches process the same feature map. Read the samples left to right as 1×1, reduced 3×3, large-kernel branch, and pooled projection.',
      28, 256, 'inception', 'One map from each of four branches'),
    feature('inception4e', 'Concatenation keeps every branch along the channel axis. Later blocks can combine detail from one scale with context from another.', 14, 832, 'inception'),
  ]),
  classifier('resnet18', 'Refine features along a shortcut', [
    feature('stage1_1', 'Two 3×3 convolutions learn a residual correction. Adding the input preserves the original response while sharpening parts of the dog.', 56, 64, 'residual'),
    feature('stage2_1', 'The first block in this stage halves the grid. A stride-2 shortcut projects the input to the same shape as the correction before addition.', 28, 128, 'residual'),
  ]),
  classifier('resnet50', 'Follow the bottleneck and its shortcut', [
    feature('stem_conv', 'The stem samples the image with a stride-2 convolution. Outline and fur patterns produce different early feature maps.', 112, 64),
    feature('stage1_1', 'The bottleneck reduces the inner width, applies a 3×3 spatial filter, and expands to 256 channels. The map shows the residual branch added to the 1×1 projection.',
      56, 256, 'residual', 'Sample maps after F(x) + projection(x)'),
    feature('stage4_3', 'The final identity skip carries a 7×7 map. Global pooling can now summarize each channel over the whole scene.', 7, 2048, 'residual'),
  ]),
  classifier('resnext50-32x4d', 'Filter with 32 parallel channel groups', [
    feature('stage1_1', 'The middle 3×3 conv divides the bottleneck into 32 groups of four channels. Each group can respond to a different pattern, then a 1×1 conv mixes them.',
      56, 256, 'inception', 'Illustrative responses from different channel groups'),
    feature('stage2_1', 'As in ResNet, a projection brings the shortcut to the same width and resolution as the main path.', 28, 512, 'residual'),
  ]),
  classifier('se-resnet50', 'Give the dog’s strongest channels more weight', [
    squeeze('stage1_1', 256, 16, 'Average each channel across the image, squeeze to 16 features, and excite 256 sigmoid gates. Brighter entries scale their channels more strongly.'),
    feature('stage2_1', 'Scaling changes the strength of the residual features while keeping the pixel grid. The shortcut is added after the channel gates.', 28, 512, 'residual'),
  ]),
  classifier('mobilenet-v2', 'Filter each channel independently', [
    feature('stage1_1', 'Depthwise filters work on individual channels. A 1×1 linear projection then mixes the responses into 16 output channels.',
      112, 16, 'depthwise'),
    feature('stage2_1', 'Expansion creates more channels to filter. The depthwise stride reduces the grid before the narrower output projection.', 56, 24, 'depthwise'),
    feature('stage2_2', 'This block preserves width and resolution. Its identity shortcut can carry a useful earlier response forward.', 56, 24, 'residual'),
  ]),
  classifier('efficientnet-b0', 'Gate the expanded features inside an MBConv', [
    feature('stage2_1', 'Expansion provides more maps for depthwise filtering. Each map reacts to its own local pattern.', 56, 24, 'depthwise'),
    squeeze('stage3_1', 144, 6, 'The 5×5 depthwise convolution filters the 144 expanded channels. The squeeze layer is one quarter of the 24 input channels, then the excitation gates rescale all 144 maps.'),
    feature('stage3_2', 'Projection restores a compact 40-channel feature map. An identity shortcut adds the matching input.', 28, 40, 'residual'),
  ]),
  {
    presetId: 'faster-rcnn', title: 'Propose boxes, then classify them', input: streetInput(800),
    steps: [pyramidStep(), ...rpnSteps, boxStep],
    output: 'The illustrated detections are a car box and a person box. The computed chain shape is the fixed set of proposal class logits.',
  },
  {
    presetId: 'yolov1', title: 'Read detections from a 7×7 grid', input: streetInput(448),
    steps: [
      { layerId: 'conv24', text: 'The last convolution sees a 7×7 feature map. Its 1,024 channels encode context from across the street scene.',
        visual: () => ({ kind: 'maps', maps: streetFeatures(7), total: 1024, caption: 'Selected 7 × 7 feature maps' }) },
      { layerId: 'head', text: 'Every grid cell predicts two boxes with confidences and one shared set of 20 class scores. Bright cells are near the car and person centers.',
        visual: () => ({ kind: 'image', channels: [confidence(7, 0.65)], caption: 'Illustrative maximum box confidence per cell' }) },
    ],
    output: 'A 7×7×30 grid of box values and class scores. High-confidence cells provide the candidate detections.',
  },
  {
    presetId: 'retinanet', title: 'Score each anchor across the pyramid', input: streetInput(800),
    steps: [
      pyramidStep(true),
      { layerId: 'retina_head', text: 'Two towers predict class logits and box offsets from nine anchors at each location. During training, focal loss reduces the influence of easy background examples.',
        visual: detections },
    ],
    output: 'Dense class scores and box offsets on each pyramid level. Decoding the strong responses can recover the two illustrated boxes.',
  },
  {
    presetId: 'fpn', title: 'Add coarse context back into finer maps',
    input: { kind: 'image', description: 'C2 is the finest feature map from the street scene. The other backbone maps are assumed at coarser scales.',
      visual: () => ({ kind: 'maps', maps: streetFeatures(80), total: 256, caption: 'Selected C2 channels · reduced preview' }) },
    steps: [pyramidStep()],
    output: 'Five maps at different scales. A detection head can look for large and small objects on different levels.',
  },
  {
    presetId: 'unet-2015', title: 'Trace cell boundaries with cropped skips',
    input: { kind: 'image', description: 'One 572×572 microscopy tile with several overlapping cell-like structures.', visual: cellImage },
    steps: [
      { layerId: 'unet', part: 'Encoder', shape: [1, 1024, 28, 28],
        text: 'Repeated pooling shrinks the tile. The bottleneck summarizes the position of cell clusters on a 28×28 grid.',
        visual: () => {
          const feature = resize(cellImage().channels[0], 28, 28)
          return { kind: 'maps', maps: [conv(feature, kernels.blur), relu(conv(feature, kernels.edgeX))], total: 1024,
            caption: 'Two sample channels at the bottleneck' }
        } },
      { layerId: 'unet', part: 'Decoder', text: 'The decoder upsamples and fuses each cropped skip at its matching scale. Those finer features help the prediction follow cell boundaries in the central tile.',
        visual: semanticMask },
    ],
    output: 'Cell and background logits for every pixel of the central 388×388 tile.',
  },
  {
    presetId: 'mask-rcnn', title: 'Turn one person box into a pixel mask', input: streetInput(800),
    steps: [
      pyramidStep(), ...rpnSteps, boxStep,
      { layerId: 'roi_heads', part: 'Mask crop', shape: [1, 1000, 256, 14, 14],
        text: 'The mask branch uses a 14×14 RoIAlign crop so more spatial detail survives. Here is a visual proxy for one proposal around the person.', visual: roiCrop },
      { layerId: 'roi_heads', part: 'Mask logits', shape: [1, 1000, 91, 28, 28],
        text: 'Convolution and learned upsampling give a 28×28 mask for each class. This preview thresholds the person channel for one proposal.',
        visual: instanceMask },
    ],
    output: 'Class and box predictions plus a 28×28 mask for each modeled region and class.',
  },
]
