import { fmt, n, shapeTex } from '../tex'
import { DimensionError, type ExplainStep, type LayerDef, type Shape } from '../types'
import { RESNET50_STAGES, residualStage } from './vision-blocks'
import { bool, choice, halfImage, imageShape, imageWith, int, ledgerSteps, shapeStep, type Tensor, VisionGraph } from './vision-graph'

const fpn: LayerDef = {
  type: 'FPN', label: 'Feature pyramid', category: 'conv',
  description: 'Build a pyramid with lateral 1×1 projections, top-down fusion and 3×3 output convolutions. With resnet50_tail, the 13 ResNet-50 bottlenecks of C3–C5 are part of this layer and of its parameter count.',
  params: [
    int('out_channels', 256),
    bool('resnet50_tail', false, 'Compute C3–C5 from a 256-channel ResNet-50 C2 input. Otherwise they are implicit inputs.'),
    choice('first_level', 'p2', ['p2', 'p3'], 'Finest pyramid output. P3 omits the C2 lateral projection.'),
    choice('extra_levels', 'pool', ['none', 'pool', 'conv'], 'Pool adds P6. Conv applies two stride-2 convolutions to produce P6 and P7.'),
  ],
  compute(input, p, ctx) {
    imageShape(input, 'FPN')
    const tail = p.resnet50_tail
    const first = p.first_level === 'p2' ? 0 : 1
    const channels = p.out_channels as number
    if (tail && input[1] !== 256) throw new DimensionError('The ResNet-50 tail expects a 256-channel C2 feature map.')
    const g = new VisionGraph(ctx)
    const taps: Tensor[] = [g.show('input', 'C2', 'input', input)]
    for (let i = 1; i < 4; i++) {
      taps.push(tail ? residualStage(g, taps[i - 1], i) : g.show(
        `c${i + 2}`, `C${i + 2}`, 'input', halfImage(imageWith(taps[i - 1].shape, input[1] * 2 ** i)), [],
        { note: 'Implicit backbone feature map. Its channels double and its spatial dimensions halve, rounded up.' },
      ))
    }
    const backboneEntries = g.ledger.length
    let higher: Tensor | undefined
    const levels: [string, Tensor][] = []
    for (let i = 3; i >= first; i--) {
      const level = i + 2
      let inner = g.conv(`lateral${level}`, `C${level} lateral 1×1`, taps[i], channels, 1)
      if (higher) {
        inner = g.show(`merge${level}`, 'Resize + add', 'residual', inner.shape, [inner, higher], {
          note: 'Resize the top-down feature map to the lateral shape using nearest-neighbor interpolation, then add elementwise.',
        })
      } else {
        inner = g.show(`merge${level}`, 'Start top-down path', 'elementwise', inner.shape, [inner])
      }
      higher = inner
      levels.unshift([`P${level}`, g.conv(`p${level}`, `P${level} · 3×3`, inner, channels, 3, 1, 1)])
    }
    const p5 = levels.at(-1)![1]
    if (p.extra_levels === 'pool') {
      levels.push(['P6', g.op('p6', 'P6 · stride-2 pool', 'elementwise', p5, 'MaxPool2d', { kernel_size: 1, stride: 2 })])
    } else if (p.extra_levels === 'conv') {
      const p6 = g.conv('p6', 'P6 · stride-2 conv', p5, channels, 3, 2, 1)
      const child = new VisionGraph(ctx, 'p7.')
      const source = child.show('x', 'P6', 'input', p6.shape)
      const y = child.conv('conv', '3×3 · stride 2', child.activate('relu', source, 'ReLU'), channels, 3, 2, 1)
      levels.push(['P6', p6], ['P7', g.block('p7', 'P7 · stride-2 conv', [p6], child, y)])
    }
    const neck = g.ledger.slice(backboneEntries)
    const tailEntries = g.ledger.slice(0, backboneEntries).map((e, i) => ({ ...e, label: `C${i + 3} stage · ${RESNET50_STAGES[i + 1][1]} bottlenecks` }))
    const sum = (entries: typeof neck) => entries.reduce((total, e) => total + e.count, 0)
    const tailTotal = sum(tailEntries)
    const neckTotal = sum(neck)
    const level = (name: string, tap: Tensor, out: Tensor): ExplainStep =>
      shapeStep(`${name}: C${name.slice(1)} lateral 1×1, then 3×3`, '(C_l, H_l, W_l) \\to (C_{out}, H_l, W_l)', tap.shape.slice(1), out.shape.slice(1))
    const dimensions: ExplainStep[] = [
      { label: `Chain carries ${levels[0][0]}`, formula: 'M_l=\\operatorname{Conv}_{1\\times1}(C_l)+\\operatorname{Resize}(M_{l+1})' },
      { label: 'Output of each level', formula: 'P_l=\\operatorname{Conv}_{3\\times3}(M_l)' },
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
      'Resize each coarse map to the next lateral resolution. Heads reuse weights across pyramid levels.')
    if (tail) {
      result.warnings = [`resnet50_tail = true: this layer also computes the 13 ResNet-50 bottlenecks of C3–C5 (${fmt(tailTotal)} of its ${fmt(tailTotal + neckTotal)} parameters). The FPN neck alone has ${fmt(neckTotal)}.`]
    }
    return result
  },
}

const pyramidParams = [
  int('first_level', 2, 2, 'Index of the finest pyramid level represented by the chain.'),
  { ...int('levels', 5, 1, 'Number of pyramid maps, including the finest map.'), max: 6 },
]
const anchorsParam = (value: number) => int('anchors_per_location', value, 1, 'Number of box templates centered at each feature-map location.')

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
    { label: 'Anchor templates per location', formula: 'A', result: n(anchors) },
    { label: 'Total anchors per image', formula: 'A\\sum_l H_l W_l', substitution: `${n(anchors)}\\left(${areas.map(n).join('+')}\\right)`, result: n(anchors * areas.reduce((a, b) => a + b, 0)) },
  ]
}

const rpn: LayerDef = {
  type: 'RPN', label: 'Region proposal network', category: 'conv',
  description: 'Stage 1 scores anchor templates and refines them into candidate RoIs. The finest feature map passes through the chain.',
  params: [...pyramidParams, anchorsParam(3), int('proposals', 1000, 1, 'Fixed number of proposals retained per image.')],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const anchors = p.anchors_per_location as number
    const maps = pyramid(imageShape(input, 'RPN'), p.first_level as number, p.levels as number)
    const finest = g.show('pyramid', 'Pyramid · finest map', 'input', input)
    const anchorMap = g.show('anchors', 'Anchor templates', 'input', [input[0], anchors, input[2], input[3]], [finest], {
      spatial: { kind: 'anchors' },
      note: 'At each location, place A fixed boxes at that level’s scale and aspect ratios.',
    })
    const head = new VisionGraph(ctx, 'head.')
    const feature = head.show('x', 'Feature map', 'input', input)
    const shared = head.activate('relu', head.conv('shared', '3×3 shared conv', feature, input[1], 3, 1, 1), 'ReLU')
    const objectness = head.conv('objectness', 'Objectness logits', shared, anchors, 1)
    const deltas = head.conv('deltas', 'Box deltas', shared, 4 * anchors, 1)
    const headBlock = g.block('head', 'Shared RPN head', [finest], head, objectness, 'The same weights run on every level.', { shapes: [objectness.shape, deltas.shape] })
    const detail = new VisionGraph(ctx)
    const outputs: [string, Tensor][] = []
    for (const { name, shape } of maps) {
      const feature = detail.show(name, `${name} · shared head`, 'input', shape)
      const score = detail.show(`${name}_cls`, `${name} objectness`, 'output', imageWith(shape, anchors), [feature])
      const box = detail.show(`${name}_box`, `${name} box deltas`, 'output', imageWith(shape, 4 * anchors), [feature])
      outputs.push([`${name} objectness logits`, score], [`${name} anchor box deltas`, box])
    }
    const predictions = g.block('predictions', 'Per-level predictions', [headBlock], detail, outputs[0][1], undefined, {
      shapes: [outputs[0][1].shape, outputs[1][1].shape],
    })
    const boxes = g.show('proposals', 'Retained proposals', 'output', [input[0], p.proposals as number, 4], [predictions, anchorMap], {
      note: 'Decode and clip refined anchors, rank by objectness, and use non-maximum suppression to remove overlaps. This diagram assumes a fixed retained count.',
    })
    const first = p.first_level as number
    const result = g.finish('rpn', 'Region proposal network', finest, [['Chain feature map (P' + first + ' passes through)', finest], ...outputs, ['Retained proposal coordinates', boxes]], [
      ...anchorSteps(maps, anchors),
      shapeStep('Objectness logits: one per anchor', '(C, H, W) \\to (A, H, W)', input.slice(1), imageWith(input, anchors).slice(1)),
      shapeStep('Box deltas: four per anchor', '(C, H, W) \\to (4A, H, W)', input.slice(1), imageWith(input, 4 * anchors).slice(1)),
      { label: 'Proposals kept after decoding, ranking and NMS', formula: '(N, R, 4)', result: shapeTex(boxes.shape) },
      { label: `Carried forward in the chain: the finest pyramid map P${first}, unchanged`, formula: 'y = P_{\\text{first}}', result: shapeTex(finest.shape) },
    ])
    result.warnings = [`Carries P${first} forward; see Inside view for ${(p.proposals as number).toLocaleString('en-US')} proposals.`]
    return result
  },
}

const roiHeads: LayerDef = {
  type: 'RoIHeads', label: 'RoI heads', category: 'conv',
  description: 'Stage 2 uses fixed-size RoIAlign crops for classification, box regression and optional mask prediction.',
  params: [
    int('classes', 91, 2, 'Number of class scores, including background.'),
    int('proposals', 1000, 1, 'Fixed RoIs per image. All RoIs share weights, so this only changes activation shapes.'),
    int('box_hidden', 1024, 1, 'Width of each of the two box-head fully connected layers.'),
    bool('mask', false, 'Add a per-class mask branch with its own RoIAlign.'),
    { ...int('mask_channels', 256, 1, 'Channels in the mask-head convolutions.'), visible: (p) => p.mask === true },
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const [batch, channels] = imageShape(input, 'RoI heads')
    const classes = p.classes as number
    const count = p.proposals as number
    const hidden = p.box_hidden as number
    const map = g.show('x', 'Finest pyramid map', 'input', input)
    const rois = g.show('rois', 'Proposal boxes', 'input', [batch, count, 4])
    const boxHead = new VisionGraph(ctx, 'box.')
    const boxCrops = boxHead.show('crop', 'Box RoIAlign · 7×7', 'input', [batch, count, channels, 7, 7], [], { spatial: { kind: 'crop' } })
    const flat = boxHead.op('flatten', 'Flatten crop', 'elementwise', boxCrops, 'Flatten', { start_dim: 2 })
    const first = boxHead.activate('relu1', boxHead.op('fc1', 'Fully connected', 'linear', flat, 'Linear', { out_features: hidden }), 'ReLU')
    const second = boxHead.activate('relu2', boxHead.op('fc2', 'Fully connected', 'linear', first, 'Linear', { out_features: hidden }), 'ReLU')
    const boxFeatures = g.block('box', 'Box RoIAlign → 2 FC', [map, rois], boxHead, second,
      'Assign each RoI to a pyramid level by size. Bilinearly sample each bin on that map to get a fixed 7×7 crop.',
      { spatial: { kind: 'crop' } })
    const logits = g.op('class', 'Class logits', 'output', boxFeatures, 'Linear', { out_features: classes })
    const rawDeltas = g.op('deltas', 'Class-specific box deltas', 'linear', boxFeatures, 'Linear', { out_features: classes * 4 })
    const deltas = g.show('box_output', 'Box deltas', 'output', [batch, count, classes, 4], [rawDeltas])
    const outputs: [string, Tensor][] = [['Box RoIAlign crops', boxCrops], ['Chain output · class logits', logits], ['Class-specific box deltas', deltas]]
    const dimensions: ExplainStep[] = [
      { label: 'Fixed RoIs per image', formula: 'R', result: n(count) },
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
        'The fixed-R diagram sends every RoI through the mask head.', { spatial: { kind: 'crop' } })
      outputs.push(['Mask RoIAlign crops', { ...crop, shape: [batch, count, channels, 14, 14] }], ['Per-class mask logits', masks])
      dimensions.push(
        shapeStep('Mask RoIAlign crop', '(C, H, W) \\to (C, 14, 14)', input.slice(1), [channels, 14, 14]),
        shapeStep('Mask head: 2×2 up-convolution doubles the resolution, then 1×1 per-class logits', '(C, 14, 14) \\to (K, 28, 28)', [width, 14, 14], [classes, 28, 28]),
      )
    }
    return g.finish('roi-heads', 'RoI heads', logits, outputs, dimensions, undefined, 'The actual number of RoIs varies. Here R controls activation sizes and all regions share the same weights.')
  },
}

const retinaNetHead: LayerDef = {
  type: 'RetinaNetHead', label: 'RetinaNet head', category: 'conv',
  description: 'Dense anchors with separate classification and box regression towers, sharing weights across pyramid levels.',
  params: [
    { ...pyramidParams[0], default: 3 }, pyramidParams[1], anchorsParam(9),
    int('classes', 91, 1, 'Number of independent class logits predicted for each anchor.'),
    int('depth', 4, 1, 'Number of 3×3 hidden convolutions in each tower.'),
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
        x = child.activate(`relu${i}`, child.conv(`conv${i}`, '3×3 conv', x, input[1], 3, 1, 1), 'ReLU')
      }
      x = child.conv('predict', '3×3 prediction', x, out, 3, 1, 1)
      return g.block(id, label, [feature], child, x, 'One tower reused at every feature pyramid level.')
    }
    const cls = tower('cls', 'Classification tower', anchors * classes)
    const box = tower('box', 'Box regression tower', 4 * anchors)
    const anchorsMap = g.show('anchors', 'Anchor templates', 'input', imageWith(input, anchors), [feature], { spatial: { kind: 'anchors' } })
    const outputs: [string, Tensor][] = []
    const detail = new VisionGraph(ctx)
    const classMaps: Tensor[] = []
    const boxMaps: Tensor[] = []
    for (const { name, shape } of maps) {
      const level = detail.show(name, name, 'input', shape)
      const clsOutput = detail.show(`${name}_cls`, `${name} class logits`, 'output', imageWith(shape, anchors * classes), [level])
      const boxOutput = detail.show(`${name}_box`, `${name} box deltas`, 'output', imageWith(shape, 4 * anchors), [level])
      classMaps.push(clsOutput)
      boxMaps.push(boxOutput)
      outputs.push([`${name} class logits`, clsOutput], [`${name} box deltas`, boxOutput])
    }
    const total = maps.reduce((sum, { shape: [, , h, w] }) => sum + h * w * anchors, 0)
    const allClasses = detail.show('all_cls', 'All anchor logits', 'concat', [input[0], total, classes], classMaps)
    const allBoxes = detail.show('all_box', 'All anchor box deltas', 'concat', [input[0], total, 4], boxMaps)
    const predictions = g.block('predictions', 'Per-level predictions', [cls, box, anchorsMap], detail, classMaps[0], undefined,
      { shapes: [classMaps[0].shape, boxMaps[0].shape] })
    outputs.push(['Concatenated class logits', allClasses], ['Concatenated box deltas', allBoxes])
    return g.finish('retina-head', 'RetinaNet head', predictions, outputs,
      [...anchorSteps(maps, anchors),
        { label: 'Classification tower output channels: K logits per anchor', formula: 'A\\cdot K', substitution: `${n(anchors)}\\cdot ${n(classes)}`, result: n(anchors * classes) },
        { label: 'Box tower output channels: four deltas per anchor', formula: '4A', substitution: `4\\cdot ${n(anchors)}`, result: n(4 * anchors) },
        shapeStep('Per-level class logits', '(C, H, W) \\to (AK, H, W)', input.slice(1), imageWith(input, anchors * classes).slice(1)),
        { label: `Chain carries ${maps[0].name} class logits`, formula: '(N,A K,H_{min},W_{min})' },
        { label: 'Focal loss downweights easy examples', formula: '\\mathrm{FL}(p_t)=-\\alpha_t(1-p_t)^\\gamma\\log(p_t)' }])
  },
}

const yoloV1Head: LayerDef = {
  type: 'YOLOv1Head', label: 'YOLOv1 head', category: 'conv',
  description: 'Two fully connected layers predict class scores and bounding boxes jointly for all grid cells.',
  params: [
    int('grid_size', 7, 1, 'Number of cells along each axis of the square grid.'),
    int('boxes_per_cell', 2, 1, 'Number of boxes per cell, each with four coordinates and one confidence.'),
    int('classes', 20, 1, 'Number of class scores shared by the boxes in each cell.'),
    int('hidden', 4096, 1, 'Width of the first fully connected layer.'),
  ],
  compute(input, p, ctx) {
    const g = new VisionGraph(ctx)
    const grid = p.grid_size as number
    const boxes = p.boxes_per_cell as number
    const classes = p.classes as number
    const perCell = 5 * boxes + classes
    const x = g.show('x', 'Features', 'input', imageShape(input, 'YOLOv1 head'))
    if (input[2] !== grid || input[3] !== grid) throw new DimensionError(`YOLOv1 head needs a ${grid}×${grid} feature map. Adjust grid_size or the backbone.`)
    const flat = g.op('flat', 'Flatten', 'elementwise', x, 'Flatten')
    const hidden = g.activate('activation', g.op('fc1', 'Fully connected (flat → hidden)', 'linear', flat, 'Linear', { out_features: p.hidden }), 'Leaky ReLU')
    const dropout = g.op('dropout', 'Dropout', 'elementwise', hidden, 'Dropout')
    const predictions = g.op('fc2', 'Predict grid values', 'linear', dropout, 'Linear', { out_features: grid * grid * perCell })
    const output = g.show('grid', 'Prediction grid', 'output', [input[0], grid, grid, perCell], [predictions], {
      spatial: { kind: 'grid', size: grid },
      note: 'Each cell predicts B boxes, each with coordinates and confidence, and one shared vector of class scores.',
    })
    const boxOutput = g.show('boxes', 'Coordinates and confidence', 'output', [input[0], grid, grid, boxes, 5], [output])
    const classOutput = g.show('scores', 'Class scores', 'output', [input[0], grid, grid, classes], [output])
    return g.finish('yolov1-head', 'YOLOv1 head', output, [['Chain output · prediction grid', output], ['Boxes and confidence', boxOutput], ['Shared class scores', classOutput]],
      [
        { label: 'Values per grid cell', formula: '5B+C', substitution: `5\\cdot${n(boxes)}+${n(classes)}`, result: n(perCell) },
        { label: 'Flattened feature map', formula: 'C\\cdot S\\cdot S', substitution: `${n(input[1])}\\cdot ${grid}\\cdot ${grid}`, result: n(input[1] * grid * grid) },
        { label: 'Prediction vector', formula: 'S\\cdot S\\cdot(5B+C)', substitution: `${grid}\\cdot ${grid}\\cdot ${n(perCell)}`, result: n(grid * grid * perCell) },
        shapeStep('Reshaped into the grid', '(N, S^2(5B+C)) \\to (N, S, S, 5B+C)', [input[0], grid * grid * perCell], output.shape),
      ])
  },
}

export const visionDetection = [fpn, rpn, roiHeads, retinaNetHead, yoloV1Head]
