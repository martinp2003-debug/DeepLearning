import type { ExampleStep, WorkedExample } from './types'
import { cellImage, streetImage } from './vision.synth'
import {
  PREDICTED, boxesVersus, labelled, maskBoxes, maskCrop, maskLogits, maskOnPhoto, maskProposals, maskVersus, objectness, personBoxOnPhoto, pyramidStrip,
  retinaAnchors, retinaFinal, retinaScores, street, unetDecoder, unetEncoder, unetResult, unetSkips, unetVersus,
  yoloConfidence, yoloEarlyMaps, yoloFinal, yoloGrid, yoloLateMaps, yoloMidMaps, yoloRawBoxes,
} from './vision-dense.synth'

const streetInput = (size: number): WorkedExample['input'] => ({
  kind: 'image',
  description: 'One street photo with a car in the foreground and a smaller person to its right. The network must find both and draw a box around each.',
  visual: () => ({ kind: 'image', channels: streetImage(), caption: `${size} × ${size} RGB input · reduced illustration` }),
})

const maskPyramid = () => pyramidStrip([
  { label: 'P2 · 200×200', size: 48, car: 0.15, person: 0.95 },
  { label: 'P4 · 50×50', size: 24, car: 0.6, person: 0.55 },
  { label: 'P6 · 13×13', size: 12, car: 0.95, person: 0.15 },
])

const rpnSteps: ExampleStep[] = [
  {
    layerId: 'rpn', part: 'Objectness', shape: [1, 3, 200, 200], op: '3×3 conv, then 1×1 conv',
    text: 'At each position of every level, 3 anchors (reference boxes) are scored for “is there an object here?”, whatever its class. The bright cells are near the car and the person.',
    visual: objectness,
  },
  {
    layerId: 'rpn', part: 'Proposals', shape: [1, 1000, 4], op: 'shift, NMS, keep 1,000',
    text: 'The network also predicts how to move and resize each anchor to fit its object. Boxes are sorted by score, near-duplicates are removed, and the best 1,000 go on to the next stage.',
    visual: maskProposals,
  },
]

export const examples: WorkedExample[] = [
  {
    presetId: 'yolov1', title: 'Read detections from a 7×7 grid', input: streetInput(448),
    steps: [
      { layerId: 'conv1', op: '7×7 conv, 64, stride 2',
        text: 'The first layer slides 64 filters of 7×7 over the photo, 2 pixels at a time. Each map answers a simple question, such as “is there a vertical edge here?”, and 448×448 becomes 224×224.',
        visual: yoloEarlyMaps },
      { layerId: 'pool4', op: '2×2 max pool',
        text: 'Max pooling keeps the strongest response of each 2×2 block. After 4 pools and 16 convolutions the photo is a 14×14 map, each position summarising 32×32 pixels, and maps respond to parts, not edges.',
        visual: yoloMidMaps },
      { layerId: 'conv22', op: '3×3 conv, 1024, stride 2',
        text: 'A stride-2 convolution brings the map to 7×7: one position per cell of the grid the head will read. Each cell now stands for 64×64 pixels, and the car and the person fall in different cells.',
        visual: yoloLateMaps },
      { layerId: 'head', part: 'Grid', op: '2 linear layers → 7×7×30',
        text: 'The head flattens the 7×7×1,024 features and passes them through two linear layers: 7×7×30 numbers, 30 per cell. A cell is in charge of the objects whose centre falls inside it.',
        before: () => yoloLateMaps(), visual: yoloGrid },
      { layerId: 'head', part: 'Confidence', op: 'read 2 confidences per cell',
        text: 'Each cell gives 2 boxes, each with a confidence. The cell holding an object’s centre is responsible for it (orange); the more violet a cell, the higher its best confidence.',
        visual: yoloConfidence },
      { layerId: 'head', part: 'Raw boxes', op: 'decode 2 boxes per cell',
        text: 'Each cell writes 2 boxes (98 in all) and 20 class scores. Cells near an object also propose boxes that cover it, so they pile up. Only the boxes above a low confidence are drawn here.',
        visual: yoloRawBoxes },
      { layerId: 'head', part: 'Final boxes', op: 'score, then NMS',
        text: 'Score = confidence × class probability. Non-maximum suppression keeps the best box of each pile and removes the boxes that overlap it by more than half, leaving one box for the car and one for the person.',
        visual: yoloFinal },
    ],
    training: {
      text: 'The prediction is compared with the real boxes: squared errors on box position and size (×5) and on the class in responsible cells, and on confidence everywhere (empty cells ×0.5, pushed towards 0).',
      op: 'sum-squared error',
      visual: () => boxesVersus([labelled(PREDICTED.yolo.car, 'car', 0.84), labelled(PREDICTED.yolo.person, 'person', 0.77)]),
      backprop: 'One loss, one pass back: the error goes through the two linear layers (78 % of the weights), then the 24 convolutions. Pooling and activations have no weights; they only pass the gradient on.',
    },
    output: 'A 7×7 grid with 30 numbers per cell: 2 boxes × 5 values + 20 class scores. Only the boxes with a high score are kept as detections: here the car and the person.',
  },
  {
    presetId: 'retinanet', title: 'Score each anchor across the pyramid', input: streetInput(800),
    steps: [
      { layerId: 'fpn', op: 'top-down merge, P3–P7',
        text: 'The pyramid sends coarse, meaning-rich maps back down and adds them to the fine ones: 5 levels, P3 (stride 8) to P7 (stride 128). Here the narrow person lights up on fine levels, the car on coarse ones.',
        visual: () => pyramidStrip([
          { label: 'P3 · 100×100', size: 50, car: 0.15, person: 0.95 },
          { label: 'P5 · 25×25', size: 25, car: 0.6, person: 0.55 },
          { label: 'P7 · 7×7', size: 7, car: 0.95, person: 0.15 },
        ]) },
      { layerId: 'retina_head', part: 'Anchors', op: '9 anchors per position',
        text: 'At every position of the 5 levels, 9 reference boxes are tested: 120,087 anchors in all. These 9 sit at one position of P6; the coloured ones overlap an object with IoU ≥ 0.5 (intersection over union).',
        before: () => street(), visual: retinaAnchors },
      { layerId: 'retina_head', part: 'Scores', op: '9 anchors × 91 class logits',
        text: 'At each P3 position, the class head returns 819 logits: 9 anchors × 91 classes. The same head runs at other scales. The picture shows anchors with sigmoid scores above 5%.',
        visual: retinaScores },
      { layerId: 'retina_head', part: 'Boxes', op: 'offsets, then NMS',
        text: 'A second branch predicts 4 offsets per anchor to move and resize it onto the object. For each class, non-maximum suppression keeps the best-scoring box and suppresses boxes that overlap it too much.',
        visual: retinaFinal },
    ],
    training: {
      text: 'Each anchor is matched to a real box (IoU ≥ 0.5: object, < 0.4: background). Focal loss multiplies its loss by (1 − p_t)²: an easy anchor at p_t = 0.9 counts 100 times less.',
      op: 'focal loss',
      visual: () => boxesVersus([labelled(PREDICTED.retina.car, 'car', 0.87), labelled(PREDICTED.retina.person, 'person', 0.81)]),
      backprop: 'The loss of the 120,087 anchors flows back into the class and box branches (shared by all levels), then the pyramid and ResNet-50. Easy anchors send almost no gradient, so the few objects steer the update.',
    },
    output: 'Class scores and box corrections for every anchor of every level. Keeping the highest scores gives the two boxes shown here, the car and the person.',
  },
  {
    presetId: 'unet-2015', title: 'Trace cell boundaries with cropped skips',
    input: {
      kind: 'image', description: 'One 572×572 microscope image in grey levels, with cells that touch and overlap. The network must decide for each pixel whether it belongs to a cell.',
      visual: () => cellImage(),
    },
    steps: [
      { layerId: 'unet', part: 'Encoder', shape: [1, 1024, 28, 28], op: '4 × (2 convs, 2×2 pool)',
        text: 'Four poolings shrink the image to 28×28 positions with 1,024 features. Each position sees a large area, enough to recognise a group of cells, but their exact outline is lost.',
        visual: unetEncoder },
      { layerId: 'unet', part: 'Skips', shape: [1, 64, 392, 392], op: 'copy and crop',
        text: 'Before each pooling, the encoder keeps its map. The decoder gets a copy, cropped to its size (568² → 392²): these fine maps still hold the exact cell edges that the pooling erased.',
        visual: unetSkips },
      { layerId: 'unet', part: 'Decoder', shape: [1, 64, 388, 388], op: '2×2 up-conv, skip, 2 convs',
        text: 'The decoder doubles the size 4 times. At each level it glues the saved map to the enlarged one, then convolves. Without the skips the borders stay blurry; with them, thin gaps between cells come back.',
        visual: unetDecoder },
      { layerId: 'unet', part: 'Output', op: '1×1 conv, 2 classes',
        text: 'A last 1×1 convolution turns the 64 features of each pixel into 2 scores: cell or background. Pixels where “cell” wins are drawn in green, on the central 388×388 area.',
        visual: unetResult },
    ],
    training: {
      text: 'The prediction is compared with the true mask pixel by pixel: softmax over the 2 scores, then cross-entropy times a weight w(x), large on the thin gaps between touching cells.',
      op: 'weighted cross-entropy',
      visual: unetVersus,
      backprop: 'The error of all 388×388 pixels flows back up the decoder. At each level it also crosses the skip into the encoder, so early layers learn from a short path to the loss. Pools and crops have no weights.',
    },
    output: 'Two scores, cell and background, for every pixel of the central 388×388 area. The border is missing because the convolutions use no padding.',
  },
  {
    presetId: 'mask-rcnn', title: 'Turn one person box into a pixel mask', input: streetInput(800),
    steps: [
      { layerId: 'fpn', op: 'top-down merge, P2–P6',
        text: 'The pyramid sends coarse, meaning-rich maps back down and adds them to the fine ones: 5 levels, P2 (stride 4) to P6 (stride 64). Here the person lights up on fine levels, the car on coarse ones.',
        visual: maskPyramid },
      ...rpnSteps,
      { layerId: 'roi_heads', part: 'Box head', op: 'RoIAlign 7×7, 2 linear',
        text: 'Each proposal is resampled to a fixed 7×7 grid (RoIAlign), so boxes of any size fit the same linear layers. These give each box a class and a final correction.',
        visual: maskBoxes },
      { layerId: 'roi_heads', part: 'Mask crop', shape: [1, 1000, 256, 14, 14], op: 'RoIAlign 14×14',
        text: 'To draw an outline, the mask branch needs more detail than the classifier, so each box is resampled to 14×14 instead of 7×7. The picture shows one box, around the person.',
        before: personBoxOnPhoto,
        visual: maskCrop },
      { layerId: 'roi_heads', part: 'Mask logits', shape: [1, 1000, 91, 28, 28], op: '4 convs, 2× deconv',
        text: 'The overview shows class logits. Here the mask branch returns 28×28 logits for each proposal and class. For one “person” proposal, sigmoid turns logits into probabilities and a 0.5 threshold makes the pictured mask.',
        visual: maskLogits },
    ],
    training: {
      text: 'The prediction is compared with the real box and mask. The mask term is a per-pixel cross-entropy on the 28×28 mask of the true class only; class, box and RPN terms are added to it.',
      op: 'class + box + mask',
      visual: maskVersus,
      backprop: 'Each branch (mask, box head, RPN) sends its own gradient back. RoIAlign passes it to the 4 nearest feature values of each sample, since nothing is rounded, into the pyramid and ResNet-50.',
    },
    output: 'For each detected object: a class, a box, and a 28×28 mask that is stretched to the size of the box and pasted onto the photo to outline the object.',
    outputVisual: () => maskOnPhoto('Mask stretched to its box, on the photo'),
  },
]
