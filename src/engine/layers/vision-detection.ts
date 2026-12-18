import { fmt, n, shapeTex } from '../tex'
import { DimensionError, type ExplainStep, type LayerDef, type Shape } from '../types'
import { RESNET50_STAGES, residualStage } from './vision-blocks'
import { bool, choice, halfImage, imageShape, imageWith, int, ledgerSteps, shapeStep, type Tensor, VisionGraph } from './vision-graph'

const fpn: LayerDef = {
  type: 'FPN', label: 'Feature pyramid', category: 'conv',
  description: 'Produces feature maps at several resolutions that all know what is in the image, so a detector can find both small and large objects. It adds the coarse maps, rich in meaning, to the fine ones, rich in detail.',
  params: [
    int('out_channels', 256, 1, 'Number of channels of every pyramid map. They are all equal, so the same detection head can read each level.'),
    bool('resnet50_tail', false, 'On: this layer also computes the last three stages of ResNet-50 (named C3, C4, C5), and they count in its parameters. Off: their outputs are assumed to exist, and only the pyramid is counted.'),
    choice('first_level', 'p2', ['p2', 'p3'], 'Finest map of the pyramid. Level P2 is 4 times smaller than the image and P3 is 8 times smaller. P3 saves memory but loses the smallest objects.'),
    choice('extra_levels', 'pool', ['none', 'pool', 'conv'], 'Adds even coarser maps for very large objects. pool adds one level (P6) without parameters; conv adds two levels (P6 and P7) with learned convolutions.'),
  ],
  compute(input, p, ctx) {
    imageShape(input, 'FPN')
    const tail = p.resnet50_tail
    const first = p.first_level === 'p2' ? 0 : 1
    const channels = p.out_channels as number
    if (tail && input[1] !== 256) throw new DimensionError('With resnet50_tail on, the input must be a 256-channel C2 feature map, the output of the first stage of ResNet-50. Switch resnet50_tail off to use another backbone.')
    const g = new VisionGraph(ctx)
    const taps: Tensor[] = [g.show('input', 'C2', 'input', input, [], { note: 'The output of the first stage of the backbone (the network that reads the image). Level 2 means 2² = 4 times smaller than the image.' })]
    for (let i = 1; i < 4; i++) {
      taps.push(tail ? residualStage(g, taps[i - 1], i) : g.show(
        `c${i + 2}`, `C${i + 2}`, 'input', halfImage(imageWith(taps[i - 1].shape, input[1] * 2 ** i)), [],
        { note: `The output of a deeper backbone stage, assumed here because the app passes a single input. Each stage doubles the channels and halves H and W.` },
      ))
    }
    const backboneEntries = g.ledger.length
    let higher: Tensor | undefined
    const levels: [string, Tensor][] = []
    for (let i = 3; i >= first; i--) {
      const level = i + 2
      let inner = g.conv(`lateral${level}`, `C${level} lateral 1×1`, taps[i], channels, 1, 1, 0, true, 1, { note: 'Backbone stages have different numbers of channels. This 1×1 convolution gives them all the same number, so the maps can be added.' })
      if (higher) {
        inner = g.show(`merge${level}`, 'Resize + add', 'residual', inner.shape, [inner, higher], {
          note: 'Enlarges the coarser map by copying its values, then adds it to this level. The coarse map says what is in the image; this level says precisely where.',
        })
      } else {
        inner = g.show(`merge${level}`, 'Start top-down path', 'elementwise', inner.shape, [inner], { note: 'The coarsest map has nothing above it to add. The top-down path starts here.' })
      }
      higher = inner
      levels.unshift([`P${level}`, g.conv(`p${level}`, `P${level} · 3×3`, inner, channels, 3, 1, 1, true, 1, { note: 'A 3×3 convolution smooths the artifacts left by the enlargement. Its result is the pyramid map that the detection heads read.' })])
    }
    const p5 = levels.at(-1)![1]
    if (p.extra_levels === 'pool') {
      levels.push(['P6', g.op('p6', 'P6 · stride-2 pool', 'elementwise', p5, 'MaxPool2d', { kernel_size: 1, stride: 2 }, { note: 'Keeps one position out of two. This gives a coarser level for very large objects, without parameters.' })])
    } else if (p.extra_levels === 'conv') {
      const p6 = g.conv('p6', 'P6 · stride-2 conv', p5, channels, 3, 2, 1, true, 1, { note: 'A learned convolution with stride 2 creates a coarser level for very large objects.' })
      const child = new VisionGraph(ctx, 'p7.')
      const source = child.show('x', 'P6', 'input', p6.shape)
      const y = child.conv('conv', '3×3 · stride 2', child.activate('relu', source, 'ReLU'), channels, 3, 2, 1)
      levels.push(['P6', p6], ['P7', g.block('p7', 'P7 · stride-2 conv', [p6], child, y, 'One more coarser level: a ReLU, then a convolution with stride 2.')])
    }
    const neck = g.ledger.slice(backboneEntries)
    const tailEntries = g.ledger.slice(0, backboneEntries).map((e, i) => ({ ...e, label: `C${i + 3} stage · ${RESNET50_STAGES[i + 1][1]} bottlenecks` }))
    const sum = (entries: typeof neck) => entries.reduce((total, e) => total + e.count, 0)
    const tailTotal = sum(tailEntries)
    const neckTotal = sum(neck)
    const level = (name: string, tap: Tensor, out: Tensor): ExplainStep =>
      shapeStep(`${name}: C${name.slice(1)} lateral 1×1, then 3×3`, '(C_l, H_l, W_l) \\to (C_{out}, H_l, W_l)', tap.shape.slice(1), out.shape.slice(1))
    const dimensions: ExplainStep[] = [
      { label: `Merging two levels (C: backbone map, M: merged map, l: level). The next layer receives ${levels[0][0]}, the finest map`, formula: 'M_l=\\operatorname{Conv}_{1\\times1}(C_l)+\\operatorname{Resize}(M_{l+1})' },
      { label: 'Pyramid map P of level l: the merged map, smoothed by a 3×3 convolution', formula: 'P_l=\\operatorname{Conv}_{3\\times3}(M_l)' },
      ...levels.filter(([name]) => /^P[2-5]$/.test(name)).map(([name, out]) => level(name, taps[+name.slice(1) - 2], out)),
      ...levels.filter(([name]) => /^P[67]$/.test(name)).map(([name, out]) => shapeStep(`${name}: extra coarser level`, '(C_{out}, H, W) \\to (C_{out}, \\lceil H/2 \\rceil, \\lceil W/2 \\rceil)', levels[levels.length - 1][1].shape.slice(1), out.shape.slice(1))),
    ]
    const stages: ExplainStep[] = [
      ...(tail
        ? [{
            label: 'ResNet-50 backbone C3–C5 inside this layer (13 bottlenecks)',
            formula: 'P_{C_3} + P_{C_4} + P_{C_5}',
            substitution: tailEntries.map((e) => n(e.count)).join(' + '),
            result: n(tailTotal),
          }]
        : []),
      {
        label: 'FPN neck: lateral 1×1, output 3×3 and extra-level convolutions',
        formula: '\\sum_i P_i',
        substitution: neck.length <= 8 ? neck.map((e) => n(e.count)).join(' + ') : undefined,
        result: n(neckTotal),
      },
      ...ledgerSteps(neck, false),
      ...(tail ? ledgerSteps(tailEntries, false) : []),
    ]
    const result = g.finish('fpn', 'Feature pyramid', levels[0][1], levels, dimensions, stages,
      'The deep maps of a backbone (C5) know what is in the image but are small; the early ones (C2) are precise but know little. The pyramid goes from the top down: it enlarges each coarse map and adds it to the next finer one. The results, P2 to P5, are all rich in meaning, each at its own resolution. The number is the level: a map of level l is 2^l times smaller than the image.')
    if (tail) {
      result.warnings = [`This layer includes part of the backbone: the 13 ResNet-50 bottlenecks of C3–C5 hold ${fmt(tailTotal)} of its ${fmt(tailTotal + neckTotal)} parameters. The pyramid alone has ${fmt(neckTotal)}. Switch resnet50_tail off to count only the pyramid.`]
    }
    return result
  },
}

const pyramidParams = [
  int('first_level', 2, 2, 'Level of the input map, the finest of the pyramid. Level l is 2^l times smaller than the image, so level 2 is 4 times smaller.'),
  { ...int('levels', 5, 1, 'Number of pyramid maps to process, counting the input. Each one is half as large as the previous one. All share the same weights, so parameters do not change.'), max: 6 },
]
const anchorsParam = (value: number) => int('anchors_per_location', value, 1, 'Number of reference boxes (anchors) placed at each position, with different shapes or sizes. The network corrects them rather than drawing boxes from nothing.')

function pyramid(input: Shape, first: number, levels: number) {
  let shape = input
  return Array.from({ length: levels }, (_, i) => {
    const name = `P${first + i}`
    const feature = { name, shape }
    shape = halfImage(shape)
    return feature
  })
}

function anchorSteps(maps: ReturnType<typeof pyramid>, anchors: number): ExplainStep[] {
  const areas = maps.map(({ shape: [, , h, w] }) => h * w)
  return [
    { label: 'Number A of reference boxes (anchors) at each position', formula: 'A', result: n(anchors) },
    { label: 'Total anchors per image', formula: 'A\\sum_l H_l W_l', substitution: `${n(anchors)}\\left(${areas.map(n).join('+')}\\right)`, result: n(anchors * areas.reduce((a, b) => a + b, 0)) },
  ]
}

const rpn: LayerDef = {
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

const roiHeads: LayerDef = {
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

const retinaNetHead: LayerDef = {
  type: 'RetinaNetHead', label: 'RetinaNet head', category: 'conv',
  description: 'Detects objects in a single stage: for every reference box (anchor) at every position, it predicts the class and a correction directly, without proposing regions first.',
  params: [
    { ...pyramidParams[0], default: 3 }, pyramidParams[1], anchorsParam(9),
    int('classes', 91, 1, 'Number K of classes. Each one gets its own yes/no score per anchor, so "background" is simply a low score everywhere.'),
    int('depth', 4, 1, 'Number of 3×3 convolutions before the prediction, in each of the two branches. More of them see a wider area but cost more.'),
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const anchors = p.anchors_per_location as number
    const classes = p.classes as number
    const maps = pyramid(imageShape(input, 'RetinaNet head'), p.first_level as number, p.levels as number)
    const feature = g.show('pyramid', 'Pyramid · finest map', 'input', input)
    const tower = (id: string, label: string, out: number) => {
      const child = new VisionGraph(ctx, `${id}.`)
      let x = child.show('x', 'Feature map', 'input', input)
      for (let i = 1; i <= (p.depth as number); i++) {
        x = child.activate(`relu${i}`, child.conv(`conv${i}`, '3×3 conv', x, input[1], 3, 1, 1, true, 1, { note: 'A 3×3 convolution that refines the features. Each one widens the area seen by a position.' }), 'ReLU')
      }
      x = child.conv('predict', '3×3 prediction', x, out, 3, 1, 1)
      return g.block(id, label, [feature], child, x, id === 'cls' ? 'Predicts one score per class for each anchor. The same weights are used on every pyramid level, but not shared with the box branch.' : 'Predicts four corrections for each anchor: its position, width and height. The same weights are used on every pyramid level.')
    }
    const cls = tower('cls', 'Classification tower', anchors * classes)
    const box = tower('box', 'Box regression tower', 4 * anchors)
    const anchorsMap = g.show('anchors', 'Anchor templates', 'input', imageWith(input, anchors), [feature], { spatial: { kind: 'anchors' }, note: 'Reference boxes of several sizes and shapes, placed at every position. The two branches score and correct them.' })
    const outputs: [string, Tensor][] = []
    const detail = new VisionGraph(ctx)
    const classMaps: Tensor[] = []
    const boxMaps: Tensor[] = []
    for (const { name, shape } of maps) {
      const level = detail.show(name, name, 'input', shape)
      const clsOutput = detail.show(`${name}_cls`, `${name} class logits`, 'output', imageWith(shape, anchors * classes), [level], { note: 'One score per class and per anchor, at every position of this level.' })
      const boxOutput = detail.show(`${name}_box`, `${name} box deltas`, 'output', imageWith(shape, 4 * anchors), [level], { note: 'Four corrections per anchor: position, width and height.' })
      classMaps.push(clsOutput)
      boxMaps.push(boxOutput)
      outputs.push([`${name} class logits`, clsOutput], [`${name} box deltas`, boxOutput])
    }
    const total = maps.reduce((sum, { shape: [, , h, w] }) => sum + h * w * anchors, 0)
    const allClasses = detail.show('all_cls', 'All anchor logits', 'concat', [input[0], total, classes], classMaps, { note: 'The scores of all levels in one list, with one row per anchor.' })
    const allBoxes = detail.show('all_box', 'All anchor box deltas', 'concat', [input[0], total, 4], boxMaps, { note: 'The box corrections of all levels in one list, in the same order as the scores.' })
    const predictions = g.block('predictions', 'Per-level predictions', [cls, box, anchorsMap], detail, classMaps[0], 'The two branches run on every level of the pyramid, and the results are joined in one long list of anchors. Most of them are background, which is why training uses the focal loss.',
      { shapes: [classMaps[0].shape, boxMaps[0].shape] })
    outputs.push(['Concatenated class logits', allClasses], ['Concatenated box deltas', allBoxes])
    return g.finish('retina-head', 'RetinaNet head', predictions, outputs,
      [...anchorSteps(maps, anchors),
        { label: 'Classification tower output channels: K logits per anchor', formula: 'A\\cdot K', substitution: `${n(anchors)}\\cdot ${n(classes)}`, result: n(anchors * classes) },
        { label: 'Box tower output channels: four deltas per anchor', formula: '4A', substitution: `4\\cdot ${n(anchors)}`, result: n(4 * anchors) },
        shapeStep('Per-level class logits', '(C, H, W) \\to (AK, H, W)', input.slice(1), imageWith(input, anchors * classes).slice(1)),
        { label: `Output given to the next layer: the class scores of level ${maps[0].name}`, formula: '(N,A K,H_{min},W_{min})' },
        { label: 'Focal loss: when the true class already has a high probability p_t, its loss becomes almost 0, so training focuses on the hard cases', formula: '\\mathrm{FL}(p_t)=-\\alpha_t(1-p_t)^\\gamma\\log(p_t)' }], undefined, 'This head makes a prediction everywhere at once. One branch asks “which class?” and the other “where exactly?” for each anchor at each position. Both use the same weights on all levels of the pyramid, so parameters do not depend on the number of levels.')
  },
}

const yoloV1Head: LayerDef = {
  type: 'YOLOv1Head', label: 'YOLOv1 head', category: 'conv',
  description: 'Detects objects in one pass: the image is divided into a grid, and each cell predicts a few boxes and the class of the object centred in it.',
  params: [
    int('grid_size', 7, 1, 'Number S of cells along each side of the grid. It must match the height and width of the input features.'),
    int('boxes_per_cell', 2, 1, 'Number B of boxes predicted by each cell. Each has 5 values: 4 coordinates and a confidence score.'),
    int('classes', 20, 1, 'Number of classes. The scores are shared by all boxes of a cell, so one cell can only detect one kind of object.'),
    int('hidden', 4096, 1, 'Number of features of the first fully connected layer. It reads the whole feature map, so this layer holds most of the parameters.'),
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const grid = p.grid_size as number
    const boxes = p.boxes_per_cell as number
    const classes = p.classes as number
    const perCell = 5 * boxes + classes
    const x = g.show('x', 'Features', 'input', imageShape(input, 'YOLOv1 head'), [], { note: 'The features computed by the convolutions, with one position per grid cell.' })
    if (input[2] !== grid || input[3] !== grid) throw new DimensionError(`YOLOv1 head needs a ${grid}×${grid} feature map. Adjust grid_size or the backbone.`)
    const flat = g.op('flat', 'Flatten', 'elementwise', x, 'Flatten')
    const hidden = g.activate('activation', g.op('fc1', 'Fully connected (flat → hidden)', 'linear', flat, 'Linear', { out_features: p.hidden }), 'Leaky ReLU')
    const dropout = g.op('dropout', 'Dropout', 'elementwise', hidden, 'Dropout')
    const predictions = g.op('fc2', 'Predict grid values', 'linear', dropout, 'Linear', { out_features: grid * grid * perCell })
    const output = g.show('grid', 'Prediction grid', 'output', [input[0], grid, grid, perCell], [predictions], {
      spatial: { kind: 'grid', size: grid },
      note: 'The long vector is folded into the grid. Each cell holds 5 values per box (4 coordinates and a confidence) and one score per class, shared by its boxes.',
    })
    const boxOutput = g.show('boxes', 'Coordinates and confidence', 'output', [input[0], grid, grid, boxes, 5], [output], { note: 'For each box: its centre, width and height, and how confident the cell is that it contains an object.' })
    const classOutput = g.show('scores', 'Class scores', 'output', [input[0], grid, grid, classes], [output], { note: 'One score per class for each cell, to be multiplied by the confidence of its boxes.' })
    return g.finish('yolov1-head', 'YOLOv1 head', output, [['Chain output · prediction grid', output], ['Boxes and confidence', boxOutput], ['Shared class scores', classOutput]],
      [
        { label: 'Values per grid cell: 5 for each of the B boxes, plus one score for each of the C classes', formula: '5B+C', substitution: `5\\cdot${n(boxes)}+${n(classes)}`, result: n(perCell) },
        { label: 'Size of the flattened feature map (C_in input channels on an S × S grid)', formula: 'C_{in}\\cdot S\\cdot S', substitution: `${n(input[1])}\\cdot ${grid}\\cdot ${grid}`, result: n(input[1] * grid * grid) },
        { label: 'Prediction vector', formula: 'S\\cdot S\\cdot(5B+C)', substitution: `${grid}\\cdot ${grid}\\cdot ${n(perCell)}`, result: n(grid * grid * perCell) },
        shapeStep('Reshaped into the grid', '(N, S^2(5B+C)) \\to (N, S, S, 5B+C)', [input[0], grid * grid * perCell], output.shape),
      ], undefined, 'YOLO (You Only Look Once) treats detection as one prediction. The whole feature map is flattened and read by two fully connected layers, so every cell can use the context of the entire image. The result is folded back into a grid where each cell describes the object centred in it.')
  },
}

export const visionDetection = [fpn, rpn, roiHeads, retinaNetHead, yoloV1Head]
