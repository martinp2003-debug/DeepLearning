import { type LayerDef, DimensionError } from '../../types'
import { pyramidParams, anchorsParam, pyramid, anchorSteps } from './anchors'
import { int, VisionGraph, imageShape, imageWith, type Tensor, shapeStep } from '../vision-graph'
import { n } from '../../tex'

export const retinaNetHead: LayerDef = {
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

export const yoloV1Head: LayerDef = {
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
