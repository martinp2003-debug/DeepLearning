import type { LayerDef, ExplainStep } from '../../types'
import { pyramidParams, anchorsParam, pyramid, anchorSteps } from './anchors'
import { int, VisionGraph, imageShape, type Tensor, imageWith, shapeStep, bool } from '../vision-graph'
import { shapeTex, n } from '../../tex'

export const rpn: LayerDef = {
  type: 'RPN', label: 'Region proposal network', category: 'conv',
  description: 'First stage of a two-stage detector: it finds the regions that probably contain an object, whatever its class. The feature map passes through unchanged for the next stage.',
  params: [...pyramidParams, anchorsParam(3), int('proposals', 1000, 1, 'Number of candidate boxes kept per image for the second stage. It changes memory, not parameters.')],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const anchors = p.anchors_per_location as number
    const maps = pyramid(imageShape(input, 'RPN'), p.first_level as number, p.levels as number)
    const finest = g.show('pyramid', 'Pyramid · finest map', 'input', input, [], { note: 'The finest map of the feature pyramid. The coarser levels are assumed, because the app passes a single tensor from layer to layer.' })
    const anchorMap = g.show('anchors', 'Anchor templates', 'input', [input[0], anchors, input[2], input[3]], [finest], {
      spatial: { kind: 'anchors' },
      note: 'At each position, A reference boxes with different shapes are placed. Their size grows with the level, so coarse maps handle large objects.',
    })
    const head = new VisionGraph(ctx, 'head.')
    const feature = head.show('x', 'Feature map', 'input', input)
    const shared = head.activate('relu', head.conv('shared', '3×3 shared conv', feature, input[1], 3, 1, 1, true, 1, { note: 'A 3×3 convolution looks at the neighbourhood of each position. Both predictions below read its result.' }), 'ReLU')
    const objectness = head.conv('objectness', 'Objectness logits', shared, anchors, 1, 1, 0, true, 1, { note: 'One score per anchor: does this box contain an object, or only background? The class is decided later.' })
    const deltas = head.conv('deltas', 'Box deltas', shared, 4 * anchors, 1, 1, 0, true, 1, { note: 'Four corrections per anchor: move it in x and y, and change its width and height to fit the object.' })
    const headBlock = g.block('head', 'Shared RPN head', [finest], head, objectness, 'A small network that answers two questions for each anchor: is there an object, and how should the box be corrected? The same weights are used on every pyramid level.', { shapes: [objectness.shape, deltas.shape] })
    const detail = new VisionGraph(ctx)
    const outputs: [string, Tensor][] = []
    for (const { name, shape } of maps) {
      const feature = detail.show(name, `${name} · shared head`, 'input', shape)
      const score = detail.show(`${name}_cls`, `${name} objectness`, 'output', imageWith(shape, anchors), [feature], { note: 'One score per anchor and per position of this level: how likely the box is to contain an object.' })
      const box = detail.show(`${name}_box`, `${name} box deltas`, 'output', imageWith(shape, 4 * anchors), [feature], { note: 'Four corrections per anchor: position, width and height.' })
      outputs.push([`${name} objectness logits`, score], [`${name} anchor box deltas`, box])
    }
    const predictions = g.block('predictions', 'Per-level predictions', [headBlock], detail, outputs[0][1], 'The same head is applied to each level of the pyramid. The weights are shared, so more levels give more predictions but no more parameters.', {
      shapes: [outputs[0][1].shape, outputs[1][1].shape],
    })
    const boxes = g.show('proposals', 'Retained proposals', 'output', [input[0], p.proposals as number, 4], [predictions, anchorMap], {
      note: 'The corrected anchors are sorted by score. When several boxes cover the same object, only the best one is kept (non-maximum suppression). The real number varies; the diagram assumes it is always the value of proposals.',
    })
    const first = p.first_level as number
    const result = g.finish('rpn', 'Region proposal network', finest, [['Chain feature map (P' + first + ' passes through)', finest], ...outputs, ['Retained proposal coordinates', boxes]], [
      ...anchorSteps(maps, anchors),
      shapeStep('Objectness logits: one per anchor', '(C, H, W) \\to (A, H, W)', input.slice(1), imageWith(input, anchors).slice(1)),
      shapeStep('Box deltas: four per anchor', '(C, H, W) \\to (4A, H, W)', input.slice(1), imageWith(input, 4 * anchors).slice(1)),
      { label: 'Candidate boxes kept per image (R), with 4 coordinates each', formula: '(N, R, 4)', result: shapeTex(boxes.shape) },
      { label: `Output given to the next layer: the finest pyramid map P${first}, unchanged`, formula: 'y = P_{\\text{first}}', result: shapeTex(finest.shape) },
    ], undefined, 'Before naming objects, the detector looks for places that could contain one. At each position it places a few reference boxes (anchors), scores each one, and corrects the promising ones. The best boxes become the candidates of the second stage.')
    result.warnings = [`The output shape is the feature map P${first}, not the boxes: the app passes one tensor between layers, and the next stage needs this map. The ${(p.proposals as number).toLocaleString('en-US')} candidate boxes per image are a second result of this layer.`]
    return result
  },
}

export const roiHeads: LayerDef = {
  type: 'RoIHeads', label: 'RoI heads', category: 'conv',
  description: 'Second stage of a two-stage detector: it cuts out the features of each candidate box, then predicts its class, a more precise box and, if you want, a pixel mask.',
  params: [
    int('classes', 91, 2, 'Number K of classes, including one for "background" (no object). COCO uses 91.'),
    int('proposals', 1000, 1, 'Number R of candidate boxes per image. They all use the same weights, so this changes the shapes and memory but not the parameters.'),
    int('box_hidden', 1024, 1, 'Number of features of the two fully connected layers that describe each candidate box. The first one holds most of the parameters.'),
    bool('mask', false, 'Adds a branch that draws the outline of each object, pixel by pixel. This turns Faster R-CNN into Mask R-CNN.'),
    { ...int('mask_channels', 256, 1, 'Number of channels of the convolutions in the mask branch.'), visible: (p) => p.mask === true },
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const [batch, channels] = imageShape(input, 'RoI heads')
    const classes = p.classes as number
    const count = p.proposals as number
    const hidden = p.box_hidden as number
    const map = g.show('x', 'Finest pyramid map', 'input', input, [], { note: 'The features of the whole image. Each candidate box will be cut out of them.' })
    const rois = g.show('rois', 'Proposal boxes', 'input', [batch, count, 4], [], { note: 'The candidate boxes found by the first stage, 4 coordinates each. They are also called regions of interest (RoI).' })
    const boxHead = new VisionGraph(ctx, 'box.')
    const boxCrops = boxHead.show('crop', 'Box RoIAlign · 7×7', 'input', [batch, count, channels, 7, 7], [], { spatial: { kind: 'crop' } })
    const flat = boxHead.op('flatten', 'Flatten crop', 'elementwise', boxCrops, 'Flatten', { start_dim: 2 })
    const first = boxHead.activate('relu1', boxHead.op('fc1', 'Fully connected', 'linear', flat, 'Linear', { out_features: hidden }), 'ReLU')
    const second = boxHead.activate('relu2', boxHead.op('fc2', 'Fully connected', 'linear', first, 'Linear', { out_features: hidden }), 'ReLU')
    const boxFeatures = g.block('box', 'Box RoIAlign → 2 FC', [map, rois], boxHead, second,
      'Candidate boxes have different sizes, but a fully connected layer needs a fixed size. RoIAlign samples each box on a regular 7×7 grid, interpolating between positions. Two fully connected layers then describe its content.',
      { spatial: { kind: 'crop' } })
    const logits = g.op('class', 'Class logits', 'output', boxFeatures, 'Linear', { out_features: classes }, { note: 'One score per class for each candidate box. The class "background" rejects boxes that contain nothing.' })
    const rawDeltas = g.op('deltas', 'Class-specific box deltas', 'linear', boxFeatures, 'Linear', { out_features: classes * 4 }, { note: 'Four corrections per class for each box, because the best correction depends on the kind of object.' })
    const deltas = g.show('box_output', 'Box deltas', 'output', [batch, count, classes, 4], [rawDeltas], { note: 'The same numbers arranged by class. Only the correction of the predicted class is used.' })
    const outputs: [string, Tensor][] = [['Box RoIAlign crops', boxCrops], ['Chain output · class logits', logits], ['Class-specific box deltas', deltas]]
    const dimensions: ExplainStep[] = [
      { label: 'Number R of candidate boxes per image', formula: 'R', result: n(count) },
      shapeStep('RoIAlign crop of each proposal', '(C, H, W) \\to (C, 7, 7)', input.slice(1), [channels, 7, 7]),
      { label: 'Flattened crop fed to the first fully connected layer', formula: 'C\\cdot 7\\cdot 7', substitution: `${n(channels)}\\cdot 49`, result: n(channels * 49) },
      { label: `Class logits (${n(classes)} classes including background)`, formula: '(N, R, K)', result: shapeTex(logits.shape) },
      { label: 'Class-specific box deltas: four per class', formula: '(N, R, K, 4)', substitution: `4K = 4\\cdot ${n(classes)}`, result: n(4 * classes) },
    ]
    if (p.mask) {
      const child = new VisionGraph(ctx, 'mask.')
      const width = p.mask_channels as number
      const crop = child.show('crop', 'Mask RoIAlign · 14×14', 'input', [batch * count, channels, 14, 14], [], { spatial: { kind: 'crop' } })
      let x = crop
      for (let i = 1; i <= 4; i++) x = child.activate(`relu${i}`, child.conv(`conv${i}`, '3×3 mask conv', x, width, 3, 1, 1), 'ReLU')
      x = child.activate('up_relu', child.op('up', '2×2 up-convolution', 'linear', x, 'ConvTranspose2d',
        { out_channels: width, kernel_size: 2, stride: 2 }), 'ReLU')
      x = child.conv('prediction', 'Per-class mask logits', x, classes, 1)
      const y = child.show('out', 'Mask logits', 'output', [batch, count, classes, 28, 28], [x])
      const masks = g.block('mask', 'Mask RoIAlign → mask head', [map, rois], child, y,
        'Draws the shape of the object inside each box. It uses a finer 14×14 crop, four convolutions and a learned enlargement to 28×28, with one mask per class. In practice only the detected boxes get a mask; the diagram shows all of them.', { spatial: { kind: 'crop' } })
      outputs.push(['Mask RoIAlign crops', { ...crop, shape: [batch, count, channels, 14, 14] }], ['Per-class mask logits', masks])
      dimensions.push(
        shapeStep('Mask RoIAlign crop', '(C, H, W) \\to (C, 14, 14)', input.slice(1), [channels, 14, 14]),
        shapeStep('Mask head: 2×2 up-convolution doubles the resolution, then 1×1 per-class logits', '(C, 14, 14) \\to (K, 28, 28)', [width, 14, 14], [classes, 28, 28]),
      )
    }
    return g.finish('roi-heads', 'RoI heads', logits, outputs, dimensions, undefined, 'The first stage said where something might be; this one decides what it is. Each candidate box is cut out of the feature map and resized to a fixed grid, then small networks predict its class and correct its position. All boxes share the same weights, so their number R changes the shapes but not the parameters.')
  },
}
