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
  classifier('efficientnet-b0', 'Gate the expanded features inside an MBConv', [
    feature('stage2_1', 'The block expands its 16 channels to 96, then filters each one separately. Every map reacts to its own small pattern, at very low cost.', 56, 24, 'depthwise'),
    squeeze('stage3_1', 144, 6, 'After a 5×5 depthwise filter, a small branch averages each of the 144 channels, reduces them to 6 values, then outputs one gate per channel. The gates strengthen the channels useful for this photo.'),
    feature('stage3_2', 'A 1×1 convolution compresses the result to 40 channels. The input has the same shape, so it is added directly.', 28, 40, 'residual'),
  ]),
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
