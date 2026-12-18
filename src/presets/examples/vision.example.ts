import type { ExampleStep, Grid, Visual, WorkedExample } from './types'
import { conv, kernels, luminance, randomVector, relu, resize, softmax } from './synth'
import { cellImage, confidence, detections, dogImage, dogMaps, instanceMask, proposals, roiCrop, semanticMask, streetImage } from './vision.synth'

let dog: Grid[] | undefined
const dogInput: WorkedExample['input'] = {
  kind: 'image',
  description: 'One colour photo of a dog, 224×224 pixels with 3 channels (red, green, blue). Follow how the network turns these numbers into a score for each of 1,000 classes.',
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
      text: 'The last linear layer combines all the features into 1,000 scores, one per class. Softmax turns them into probabilities, and “golden retriever” gets the highest one.',
      visual: dogScores,
    }],
    output: '1,000 scores, one per ImageNet class, for the whole image. The highest one is “golden retriever”, followed by breeds that look similar.',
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
  description: 'One street photo with a car in the foreground and a smaller person to its right. The network must find both and draw a box around each.',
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
    text: 'The backbone gives small maps that know what is in the scene and large ones that know where. The pyramid enlarges the small maps and adds them to the large ones, so every level can recognize objects: the person on fine levels, the car on coarse ones.',
    visual: () => ({ kind: 'maps', maps: levels.map((size) => streetFeatures(Math.min(size, 80))[2]), total: levels.length,
      caption: `One map per level · ${retina ? 'P3–P7' : 'P2–P6'}` }),
  }
}

const rpnSteps: ExampleStep[] = [
  {
    layerId: 'rpn', part: 'Objectness', shape: [1, 3, 200, 200],
    text: 'At each position the network tests a few reference boxes (anchors) and scores how likely each one is to contain an object, of any class. The bright spots are near the car and the person.',
    visual: () => ({ kind: 'image', channels: [confidence(64)], caption: 'One objectness channel on P2 · reduced preview' }),
  },
  {
    layerId: 'rpn', part: 'Proposals', shape: [1, 1000, 4],
    text: 'The network also predicts how to move and resize each anchor to fit the object. Boxes are sorted by score, near-duplicates are removed, and the best 1,000 go to the next stage.',
    visual: proposals,
  },
]

const boxStep: ExampleStep = {
  layerId: 'roi_heads', part: 'Box head',
  text: 'The features of each candidate box are resampled to a fixed 7×7 grid (RoIAlign), so boxes of any size fit the same linear layers. These layers give each box a class and a final correction.',
  visual: detections,
}

export const examples: WorkedExample[] = [
  classifier('alexnet', 'How does AlexNet see the dog?', [
    feature('conv1', '64 large filters of 11×11 move four pixels at a time, so the map shrinks from 224×224 to 55×55. Each filter lights up where it finds its pattern, such as the outline of an ear.', 55, 64),
    feature('pool5', 'After five convolutions and three poolings, only 256 maps of 6×6 remain. Each value describes a large area of the photo, and the strongest ones are around the face of the dog.', 6, 256),
    hidden('fc1', 'The 256×6×6 = 9,216 values are lined up in one vector, and a linear layer mixes them into 4,096 features. This single layer holds 37.8 million weights, more than half of the network.'),
  ]),
  classifier('vgg16', 'Build up a dog from 3×3 filters', [
    feature('conv1_1', '64 small filters of 3×3 react to local changes, in the fur and along the ears. One pixel of padding keeps the size at 224×224, so no detail is lost yet.', 224, 64),
    feature('pool5', 'Stacking small filters widens the view step by step: edges become textures, then parts of the dog. Five poolings have reduced the map from 224×224 to 7×7.', 7, 512),
    hidden('fc1', 'A linear layer reads the 512 features of all 49 positions at once, with a separate weight for each. This makes 102.8 million weights, three quarters of the whole network.'),
  ]),
  classifier('googlenet', 'Look at the dog at several scales', [
    feature('conv1_conv', '64 filters of 7×7 move two pixels at a time, which halves the image to 112×112. The outlines of the ears and the snout already stand out.', 112, 64),
    feature('inception3a', 'Four branches look at the same map at different scales. From left to right: a 1×1 convolution, a 3×3 one, a third branch meant for larger patterns, and a pooling. Each gives its own channels.',
      28, 256, 'inception', 'One map from each of four branches'),
    feature('inception4e', 'The channels of the four branches are placed side by side: 256 + 320 + 128 + 128 = 832. The next block can then combine a small detail with a larger pattern found at the same place.', 14, 832, 'inception'),
  ]),
  classifier('resnet18', 'Refine features along a shortcut', [
    feature('stage1_1', 'Two 3×3 convolutions compute a correction, and the input is added to it. What was already known about the dog is kept, and the block only has to improve it.', 56, 64, 'residual'),
    feature('stage2_1', 'This block halves the map to 28×28 and doubles the channels to 128. The input no longer has the right shape for the sum, so a 1×1 convolution with stride 2 adapts it.', 28, 128, 'residual'),
  ]),
  classifier('resnet50', 'Follow the bottleneck and its shortcut', [
    feature('stem_conv', 'A first convolution of 7×7 with stride 2 halves the image. Its 64 maps separate simple patterns: some show the outline of the dog, others the texture of the fur.', 112, 64),
    feature('stage1_1', 'A bottleneck block works in three steps: a 1×1 convolution keeps 64 channels, a 3×3 one looks for patterns, and a 1×1 one expands to 256. The input, adapted by its own 1×1 convolution, is then added.',
      56, 256, 'residual', 'Sample maps after F(x) + projection(x)'),
    feature('stage4_3', 'The last block outputs 2,048 maps of 7×7. Global average pooling will then keep one number per map: how present this feature is in the photo, wherever it is.', 7, 2048, 'residual'),
  ]),
  classifier('resnext50-32x4d', 'Filter with 32 parallel channel groups', [
    feature('stage1_1', 'The 3×3 convolution is split into 32 groups of 4 channels that do not see each other, which needs 32 times fewer weights. Each group finds its own patterns, then a 1×1 convolution mixes them.',
      56, 256, 'inception', 'Illustrative responses from different channel groups'),
    feature('stage2_1', 'The map is halved to 28×28 and the channels grow to 512. As in ResNet, a 1×1 convolution gives the input the same shape, so that it can be added to the result.', 28, 512, 'residual'),
  ]),
  classifier('se-resnet50', 'Give the dog’s strongest channels more weight', [
    squeeze('stage1_1', 256, 16, 'Each of the 256 channels is averaged over the photo. A small network reduces these averages to 16 values, then outputs one gate between 0 and 1 per channel. Bright values keep their channel, dark ones reduce it.'),
    feature('stage2_1', 'Each channel is multiplied by its gate: the features useful for this dog stay strong, the others fade. Positions do not change. The input of the block is added afterwards.', 28, 512, 'residual'),
  ]),
  classifier('mobilenet-v2', 'Filter each channel independently', [
    feature('stage1_1', 'A depthwise convolution applies one 3×3 filter to each channel, without mixing them: only 9 weights per channel. A 1×1 convolution then mixes the results into 16 channels.',
      112, 16, 'depthwise'),
    feature('stage2_1', 'The block first expands 16 channels to 96, so the cheap depthwise filter has more to work with. It halves the map to 56×56, then a 1×1 convolution compresses the result to 24 channels.', 56, 24, 'depthwise'),
    feature('stage2_2', 'This block keeps the 24 channels and the 56×56 size, so its input can be added directly to its result, without any extra weight.', 56, 24, 'residual'),
  ]),
  classifier('efficientnet-b0', 'Gate the expanded features inside an MBConv', [
    feature('stage2_1', 'The block expands its 16 channels to 96, then filters each one separately. Every map reacts to its own small pattern, at very low cost.', 56, 24, 'depthwise'),
    squeeze('stage3_1', 144, 6, 'After a 5×5 depthwise filter, a small branch averages each of the 144 channels, reduces them to 6 values, then outputs one gate per channel. The gates strengthen the channels useful for this photo.'),
    feature('stage3_2', 'A 1×1 convolution compresses the result to 40 channels. The input has the same shape, so it is added directly.', 28, 40, 'residual'),
  ]),
  {
    presetId: 'faster-rcnn', title: 'Propose boxes, then classify them', input: streetInput(800),
    steps: [pyramidStep(), ...rpnSteps, boxStep],
    output: 'One box around the car and one around the person, each with a class and a score. The output shape shows the class scores of all 1,000 candidate boxes; most of them are rejected as background.',
  },
  {
    presetId: 'yolov1', title: 'Read detections from a 7×7 grid', input: streetInput(448),
    steps: [
      { layerId: 'conv24', text: 'After 24 convolutions, the 448×448 photo has become a 7×7 map with 1,024 features per position. Each position now covers a large part of the street.',
        visual: () => ({ kind: 'maps', maps: streetFeatures(7), total: 1024, caption: 'Selected 7 × 7 feature maps' }) },
      { layerId: 'head', text: 'Each of the 49 cells predicts two boxes, a confidence for each, and 20 class scores. The cell that contains the centre of an object is responsible for it: the bright cells are at the centres of the car and the person.',
        visual: () => ({ kind: 'image', channels: [confidence(7, 0.65)], caption: 'Illustrative maximum box confidence per cell' }) },
    ],
    output: 'A 7×7 grid with 30 numbers per cell: 2 boxes × 5 values + 20 class scores. Only the boxes with a high confidence are kept as detections.',
  },
  {
    presetId: 'retinanet', title: 'Score each anchor across the pyramid', input: streetInput(800),
    steps: [
      pyramidStep(true),
      { layerId: 'retina_head', text: 'At each position, nine reference boxes are tested. One branch predicts their class, the other how to correct them. Almost all contain only background, so during training the focal loss reduces the weight of these easy cases.',
        visual: detections },
    ],
    output: 'Class scores and box corrections for every anchor of every level. Keeping the highest scores gives the two boxes shown here, the car and the person.',
  },
  {
    presetId: 'fpn', title: 'Add coarse context back into finer maps',
    input: { kind: 'image', description: 'Features computed from the street photo by the first stage of a ResNet-50: 256 maps of 200×200, called C2. The three deeper and smaller maps (C3 to C5) are assumed.',
      visual: () => ({ kind: 'maps', maps: streetFeatures(80), total: 256, caption: 'Selected C2 channels · reduced preview' }) },
    steps: [pyramidStep()],
    output: 'Five maps, from 200×200 to 13×13, each with 256 channels. A detector looks for small objects on the fine maps and for large ones on the coarse maps.',
  },
  {
    presetId: 'unet-2015', title: 'Trace cell boundaries with cropped skips',
    input: { kind: 'image', description: 'One 572×572 microscope image in grey levels, with cells that touch and overlap. The network must decide for each pixel whether it belongs to a cell.', visual: cellImage },
    steps: [
      { layerId: 'unet', part: 'Encoder', shape: [1, 1024, 28, 28],
        text: 'Four poolings shrink the image to 28×28 positions with 1,024 features. Each position sees a large area, enough to recognize a group of cells, but their exact outline is lost.',
        visual: () => {
          const feature = resize(cellImage().channels[0], 28, 28)
          return { kind: 'maps', maps: [conv(feature, kernels.blur), relu(conv(feature, kernels.edgeX))], total: 1024,
            caption: 'Two sample channels at the bottleneck' }
        } },
      { layerId: 'unet', part: 'Decoder', text: 'The decoder doubles the size four times. At each level it joins the features that the encoder had saved at that size, cropped to fit. They bring back the precise outlines of the cells.',
        visual: semanticMask },
    ],
    output: 'Two scores, cell and background, for every pixel of the central 388×388 area. The border is missing because the convolutions use no padding.',
  },
  {
    presetId: 'mask-rcnn', title: 'Turn one person box into a pixel mask', input: streetInput(800),
    steps: [
      pyramidStep(), ...rpnSteps, boxStep,
      { layerId: 'roi_heads', part: 'Mask crop', shape: [1, 1000, 256, 14, 14],
        text: 'To draw an outline, the mask branch needs more detail than the classifier, so each box is resampled to 14×14 instead of 7×7. The picture shows one box, around the person.', visual: roiCrop },
      { layerId: 'roi_heads', part: 'Mask logits', shape: [1, 1000, 91, 28, 28],
        text: 'Four convolutions and a learned enlargement give one 28×28 mask per class. Only the mask of the predicted class is used: here “person”, with the pixels above the threshold shown.',
        visual: instanceMask },
    ],
    output: 'For each detected object: a class, a box, and a mask that is stretched to the size of the box to outline the object in the photo.',
  },
]
