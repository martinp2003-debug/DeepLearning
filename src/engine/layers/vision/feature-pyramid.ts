import { type LayerDef, DimensionError, type ExplainStep } from '../../types'
import { int, bool, choice, imageShape, VisionGraph, type Tensor, halfImage, imageWith, shapeStep, ledgerSteps } from '../vision-graph'
import { residualStage, RESNET50_STAGES } from './residual'
import { n, fmt } from '../../tex'

export const fpn: LayerDef = {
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
