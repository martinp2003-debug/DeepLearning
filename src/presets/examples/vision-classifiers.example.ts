import type { ExampleStep, Grid, Visual, WorkedExample } from './types'
import { conv, gauss, kernels, luminance, mix, relu, rng, softmax } from './synth'
import { blobKernel, boxKernel, fit, gabor, lazy, mapGrid, maxPoolPad, mean, mosaic, negate, unit } from './classic.synth'
import { dogImage } from './vision.synth'

// ---- ImageNet classifiers: one photo of a dog goes through GoogLeNet, ResNet-18/50 and EfficientNet-B0 ----
// Approximated: hand-made filters and seeded mixes stand in for trained weights. Sizes, channel counts and weight counts
// quoted in the texts are the real ones; every picture is computed from the previous one, but is drawn for a single map.

const LABELS = ['golden retriever', 'Labrador', 'cocker spaniel', 'Irish setter', 'tabby cat']
const SCORES = softmax([5.6, 4.3, 3.5, 2.4, 1.6, ...Array<number>(995).fill(-6)]) // illustrative
const TARGET = LABELS[0]

const scoresVisual = (caption: string): Visual => ({
  kind: 'probs', items: LABELS.map((label, i) => ({ label, p: SCORES[i] })), target: TARGET, caption,
})

const maps = (gs: Grid[], total: number, caption: string): Visual => ({ kind: 'maps', maps: gs, total, caption })

const dog = lazy(() => {
  const photo = dogImage()
  const rgb = photo.map((c) => fit(c, 112))
  const lum = luminance(rgb)
  const f = (k: number[][]) => relu(conv(lum, k))
  const tint = (w: number[]) => relu(conv(mix(rgb, w), boxKernel(7)))
  // 8 of the 64 first filters, 7×7: four edge directions, dark and bright spots, orange, blue.
  const stem = [
    f(gabor(7, 0)), f(gabor(7, Math.PI / 2)), f(gabor(7, Math.PI / 4)), f(gabor(7, -Math.PI / 4)),
    f(negate(blobKernel(7))), f(blobKernel(7)), tint([1, 0, -1]), tint([-1, 0, 1]),
  ]
  const pooled = stem.map((m) => maxPoolPad(m, 3, 2, 1)) // 112 → 56
  const contour = unit(mix(pooled.slice(0, 4).map(unit), [1, 1, 1, 1]))
  return { lum, stem, pooled, contour }
})

/** The input of the first block, drawn soft: the correction F(x) then visibly adds the missing detail. */
const soft = lazy(() => unit(conv(conv(dog().contour, kernels.blur), kernels.blur)))

/** A residual block on one map: the correction F(x) and the sum. A projection shortcut halves the map (stride 2). */
function residual(x: Grid, kind: 'basic' | 'bottleneck', stride: 1 | 2, shortcut?: string): Visual {
  const xs = unit(x)
  const first = kind === 'basic'
    ? relu(conv(xs, kernels.laplace, stride, 1))
    : mix([relu(conv(xs, kernels.edgeX, stride, 1)), relu(conv(xs, kernels.edgeY, stride, 1))], [1, 1])
  const fx = mapGrid(unit(relu(conv(unit(first), kernels.blur))), (v) => 0.6 * v)
  const carried = stride === 1 ? xs : mapGrid(fit(xs, xs.w / 2), (v) => 0.9 * v) // 1×1 conv with stride 2 on one map
  return { kind: 'flow', diagram: 'residual', x: xs, fx, sum: mix([carried, fx], [1, 1]), shortcut, caption: 'one map of the block, drawn for the dog' }
}

/** Global average pooling: one number per map. Only a few maps exist here; the others are seeded mixes of them. */
function pooledVector(count: number, seed: number): Visual {
  const base = dog().pooled.map((m) => fit(m, 7))
  const r = rng(seed)
  const values = new Float32Array(count).map(() => {
    const w = base.map(() => (r() < 0.4 ? gauss(r) : 0))
    return mean(relu(mix(base, w)))
  })
  return { kind: 'vector', values, caption: `${count.toLocaleString('en-US')} values, one per map` }
}

const dogInput: WorkedExample['input'] = {
  kind: 'image',
  description: 'One colour photo of a dog, 224×224 pixels with 3 channels (red, green, blue). Follow how the network turns these numbers into a score for each of 1,000 classes.',
  visual: () => ({ kind: 'image', channels: dogImage(), caption: '3 × 224 × 224 · reduced illustration' }),
}

const stemStep = (text: string): ExampleStep => ({
  layerId: 'stem_conv', op: '7×7 conv, stride 2', text, visual: () => maps(dog().stem, 64, '8 of the 64 maps, 112 × 112'),
})
const fcStep = (features: number): ExampleStep => ({
  layerId: 'fc', op: `${features.toLocaleString('en-US')} → 1,000, softmax`,
  text: `The last linear layer combines the ${features.toLocaleString('en-US')} numbers into 1,000 scores, one per class (${(features * 1000 + 1000).toLocaleString('en-US')} parameters). Softmax turns them into probabilities. Demo values: “golden retriever” wins.`,
  visual: () => scoresVisual('softmax of 1,000 scores · top 5'),
})

function classifier(presetId: string, title: string, steps: ExampleStep[], backprop: string): WorkedExample {
  return {
    presetId, title, input: dogInput, steps,
    training: {
      text: `The right answer is “${TARGET}”. The network gave it ${(SCORES[0] * 100).toFixed(0)}%, so the loss is −ln ${SCORES[0].toFixed(2)} = ${(-Math.log(SCORES[0])).toFixed(2)}. It is 0 at 100%, and grows fast as the right class gets less.`,
      visual: () => scoresVisual('prediction, and the right answer'),
      backprop,
    },
    output: '1,000 scores, one per ImageNet class, for the whole image. The highest one is “golden retriever”, followed by breeds that look similar.',
  }
}

// ---------------------------------------------------------------- GoogLeNet
const inceptionBranches = lazy(() => {
  const x28 = fit(dog().contour, 28)
  const b = (x: Grid) => [
    mapGrid(x, (v) => 0.9 * v), // 1×1: a new mix of the channels, same picture
    unit(relu(conv(x, kernels.laplace))), // 3×3: small details
    unit(relu(conv(x, kernels.edgeX))), // 3×3 on fewer channels: oriented edges
    unit(conv(maxPoolPad(x, 3, 1, 1), kernels.blur)), // pool, then 1×1: a thicker, blurrier version
  ]
  const first = b(x28)
  const x14 = fit(unit(mix(first, [1, 1, 1, 1])), 14)
  return { x28, first, x14, second: b(x14) }
})

function branchesView(input: Grid, maps4: Grid[], labels: string[], channels: number[], caption: string): Visual {
  return { kind: 'flow', diagram: 'branches', input, branches: labels.map((label, i) => ({ label, map: maps4[i], channels: channels[i] })), caption }
}

const googlenet = classifier('googlenet', 'Look at the dog at several scales', [
  {
    layerId: 'conv1_conv', op: '7×7 conv, stride 2',
    text: '64 filters of 7×7 move two pixels at a time, which halves the image to 112×112. The outline of the ears, snout and body already stands out. Eight of the 64 maps are shown.',
    visual: () => maps(dog().stem, 64, '8 of the 64 maps, 112 × 112'),
  },
  {
    layerId: 'inception3a', op: '4 parallel branches',
    text: 'The same 192 maps go into four branches whose results are placed side by side: 64 + 128 + 32 + 32 = 256. A 1×1 conv first shrinks the input of each 3×3 conv: 192×16 + 16×32×9 = 7,680 weights, not 55,296.',
    before: () => maps(dog().pooled.map((m) => fit(m, 28)), 192, '8 of the 192 maps, 28 × 28'),
    visual: () => branchesView(inceptionBranches().x28, inceptionBranches().first, ['1×1', '96→3×3', '16→3×3', 'pool→1×1'], [64, 128, 32, 32], 'one map per branch · 28 × 28'),
  },
  {
    layerId: 'inception4e', op: '4 parallel branches',
    text: 'Deeper, at 14×14: 528 channels in, 256 + 320 + 128 + 128 = 832 out. The next block can combine a small detail from one branch with a larger pattern from another found at the same place.',
    visual: () => branchesView(inceptionBranches().x14, inceptionBranches().second, ['1×1', '160→3×3', '32→3×3', 'pool→1×1'], [256, 320, 128, 128], 'one map per branch · 14 × 14'),
  },
  {
    layerId: 'avgpool', op: 'average of each map',
    text: 'After the last block (1,024 maps of 7×7), global average pooling keeps one number per map: how present that feature is in the photo, wherever it is.',
    visual: () => pooledVector(1024, 11),
  },
  fcStep(1024),
], 'The error goes back from the final dense layer to the photo. In each Inception block it splits into the four branches, and their gradients add up at the input of the block. Every conv has weights to update; the pooling has none.')

// ---------------------------------------------------------------- ResNet-18
const res18 = lazy(() => {
  const x = soft()
  const stage1 = residual(x, 'basic', 1)
  const stage2 = residual(stage1.kind === 'flow' && stage1.diagram === 'residual' ? stage1.sum : x, 'basic', 2, '1×1 conv, stride 2')
  const last = residual(fit(stage2.kind === 'flow' && stage2.diagram === 'residual' ? stage2.sum : x, 7), 'basic', 1)
  return { stage1, stage2, last }
})

const resnet18 = classifier('resnet18', 'Refine features along a shortcut', [
  stemStep('64 filters of 7×7 move two pixels at a time: 224×224 becomes 112×112. Some maps outline the dog, others pick out its fur or dark spots. Eight of the 64 are shown.'),
  {
    layerId: 'maxpool', op: '3×3 max pool, stride 2',
    text: 'Max pooling keeps the strongest value of each 3×3 area, moving two pixels at a time: 112×112 becomes 56×56. The blocks work at this size.',
    visual: () => maps(dog().pooled, 64, '8 of the 64 maps, 56 × 56'),
  },
  {
    layerId: 'stage1_1', op: '2 × 3×3 conv, + skip',
    text: 'Two 3×3 convs compute a correction F(x) and the block outputs x + F(x). Here F(x) sharpens the details of one map. What was already known is kept: the block only improves it.',
    visual: () => res18().stage1,
  },
  {
    layerId: 'stage2_1', op: '2 × 3×3 conv, + 1×1 skip',
    text: 'This block halves the maps to 28×28 and doubles the channels to 128. x no longer fits F(x), so the shortcut is a 1×1 conv with stride 2 (64 × 128 = 8,192 weights); then the two are added.',
    visual: () => res18().stage2,
  },
  {
    layerId: 'stage4_2', op: '2 × 3×3 conv, + skip',
    text: 'The last block works on 512 maps of 7×7. The shortcut is the identity again, so adding x costs no weight. Each value stands for a 32×32-pixel zone of the dog.',
    visual: () => res18().last,
  },
  {
    layerId: 'avgpool', op: 'average of each map',
    text: 'Global average pooling replaces each of the 512 maps of 7×7 by its mean: the dog becomes 512 numbers, how present each feature is anywhere in the photo.',
    visual: () => pooledVector(512, 12),
  },
  fcStep(512),
], 'The error goes back through every conv and fc (11.7 million weights). In every block the gradient also returns through the shortcut, unchanged, and adds to the one through F(x): the first layers still get a strong signal.')

// ---------------------------------------------------------------- ResNet-50
const res50 = lazy(() => {
  const x = soft()
  const stage1 = residual(x, 'bottleneck', 1, '1×1 conv, 64 → 256')
  const sum1 = stage1.kind === 'flow' && stage1.diagram === 'residual' ? stage1.sum : x
  const fx1 = stage1.kind === 'flow' && stage1.diagram === 'residual' ? stage1.fx : x
  // The squeeze of the next block, on its own: 256 channels → 64 → 64 → 256.
  const squeeze = unit(mapGrid(sum1, (v) => 0.9 * v))
  const small = unit(relu(conv(squeeze, kernels.edgeX)))
  const last = residual(fit(sum1, 7), 'bottleneck', 1)
  return { stage1, sum1, fx1, squeeze, small, last }
})

const resnet50 = classifier('resnet50', 'Follow the bottleneck and its shortcut', [
  stemStep('64 filters of 7×7 move two pixels at a time: 224×224 becomes 112×112. Some maps outline the dog, others pick out its fur or dark spots. Eight of the 64 are shown.'),
  {
    layerId: 'maxpool', op: '3×3 max pool, stride 2',
    text: 'Max pooling keeps the strongest value of each 3×3 area, moving two pixels at a time: 112×112 becomes 56×56. The blocks work at this size.',
    visual: () => maps(dog().pooled, 64, '8 of the 64 maps, 56 × 56'),
  },
  {
    layerId: 'stage1_1', op: '1×1 → 3×3 → 1×1, + skip',
    text: 'A bottleneck block computes F(x) with three convs, then adds x. Its input has 64 channels and its output 256, so the shortcut needs a 1×1 conv (64 → 256) to make the sum possible.',
    visual: () => res50().stage1,
  },
  {
    layerId: 'stage1_2', op: '1×1 → 3×3 → 1×1',
    text: 'Squeeze first: a 1×1 conv cuts 256 channels to 64, the 3×3 conv works on only 64, and a 1×1 conv expands back to 256. That is 69,632 weights, against 589,824 for one 3×3 conv from 256 to 256.',
    visual: () => ({
      kind: 'strip',
      frames: [
        { label: 'x: 256 maps', visual: { kind: 'image', channels: [res50().sum1], scale: 'heat' } },
        { label: '1×1 → 64 maps', visual: { kind: 'image', channels: [res50().squeeze], scale: 'heat' } },
        { label: '3×3 → 64 maps', visual: { kind: 'image', channels: [res50().small], scale: 'heat' } },
        { label: '1×1 → 256 maps', visual: { kind: 'image', channels: [mapGrid(res50().small, (v) => 0.6 * v)], scale: 'heat' } },
      ],
      caption: 'one map at each stage of the block · then + x',
    }),
  },
  {
    layerId: 'stage4_3', op: '1×1 → 3×3 → 1×1, + skip',
    text: 'The last block outputs 2,048 maps of 7×7: x + F(x) with the identity shortcut. Each value stands for a 32×32-pixel zone of the dog.',
    visual: () => res50().last,
  },
  {
    layerId: 'avgpool', op: 'average of each map',
    text: 'Global average pooling replaces each of the 2,048 maps of 7×7 by its mean: the dog becomes 2,048 numbers, how present each feature is anywhere in the photo.',
    visual: () => pooledVector(2048, 13),
  },
  fcStep(2048),
], 'The error goes back through all 53 convs and fc (25.6 million weights). At each block it splits: one part crosses 1×1 → 3×3 → 1×1, the other returns through the shortcut unchanged, or through its 1×1 conv; the two add up.')

// ---------------------------------------------------------------- EfficientNet-B0
const GATES = [0.95, 0.12, 0.7, 0.3] // illustrative: sigmoid outputs of the squeeze-and-excitation branch

const effnet = lazy(() => {
  const lum = fit(dog().lum, 56)
  const base = [unit(lum), unit(relu(conv(lum, kernels.edgeX))), unit(relu(conv(lum, kernels.edgeY))), unit(relu(conv(lum, kernels.diag)))]
  const r = rng(17)
  // 1×1 conv: every output map is a new mix of the 24 input maps (4 drawn here).
  const expanded = Array.from({ length: 8 }, (_, i) => unit(relu(mix(base, base.map((_, c) => (c === i % 4 ? 1 : 0.5 * gauss(r)))))))
  // Depthwise 5×5, stride 2: map i is filtered by its own kernel and by nothing else.
  const angles = [0, Math.PI / 2, Math.PI / 4, -Math.PI / 4]
  const tiles = angles.map((a, i) => unit(relu(conv(expanded[i], gabor(5, a), 2, 2))))
  const gated = tiles.map((t, i) => mapGrid(t, (v) => v * GATES[i]))
  const projected = Array.from({ length: 8 }, () => relu(mix(gated, gated.map(() => 0.5 + 0.6 * gauss(r)))))
  const block2 = residual(unit(projected[0]), 'bottleneck', 1)
  return { base, expanded, tiles, gated, projected, block2 }
})

const stemMaps = lazy(() => {
  const l = fit(dog().lum, 112)
  const k = [kernels.edgeX, kernels.edgeY, kernels.diag, kernels.antiDiag, kernels.laplace, kernels.blur, kernels.sharpen, negate(kernels.edgeX)]
  return k.map((kk) => relu(conv(l, kk)))
})

const efficientnet = classifier('efficientnet-b0', 'Gate the expanded features inside an MBConv', [
  {
    layerId: 'stem_conv', op: '3×3 conv, stride 2',
    text: '32 filters of 3×3 move two pixels at a time: 224×224 becomes 112×112. Eight of the 32 maps are shown: edges in several directions, and smoother versions of the dog.',
    visual: () => maps(stemMaps(), 32, '8 of the 32 maps, 112 × 112'),
  },
  {
    layerId: 'stage3_1', part: 'Expand 1×1', shape: [1, 144, 56, 56], op: '1×1 conv, 24 → 144',
    text: 'Each block starts by widening: a 1×1 conv turns the 24 maps into 144 (24 × 6), each a different mix of the 24. More channels give the next filters more to work with.',
    before: () => maps(effnet().base, 24, '4 of the 24 maps, 56 × 56'),
    visual: () => maps(effnet().expanded, 144, '8 of the 144 maps, 56 × 56'),
  },
  {
    layerId: 'stage3_1', part: 'Depthwise 5×5', shape: [1, 144, 28, 28], op: '5×5 depthwise, stride 2',
    text: 'Each of the 144 maps gets its own 5×5 filter and is never mixed with the others: 144 × 25 = 3,600 weights, instead of 518,400 for a normal 5×5 conv. The maps shrink to 28×28. Shown: maps 1 to 4.',
    visual: () => ({ kind: 'image', channels: [mosaic(effnet().tiles, 2)], scale: 'heat', caption: '4 maps, one filter each · 28 × 28' }),
  },
  {
    layerId: 'stage3_1', part: 'Channel gates', shape: [1, 144, 28, 28], op: '× gate of each channel',
    text: 'A small branch averages each map, squeezes the 144 values to 6, and gives one gate between 0 and 1 per channel (demo values). A map times its gate: 0.95 stays strong, 0.12 almost disappears.',
    visual: () => ({ kind: 'image', channels: [mosaic(effnet().gated, 2)], scale: 'heat', caption: 'gates, row by row: 0.95 · 0.12 · 0.70 · 0.30' }),
  },
  {
    layerId: 'stage3_1', part: 'Project 1×1', op: '1×1 conv, 144 → 40',
    text: 'A 1×1 conv compresses the 144 gated maps into 40 (5,760 weights), with no activation after it. The block outputs 40 maps of 28×28; no skip here, because the shape changed.',
    visual: () => maps(effnet().projected, 40, '8 of the 40 maps, 28 × 28'),
  },
  {
    layerId: 'stage3_2', op: 'expand, filter, gate, + skip',
    text: 'The next block has the same input and output shape (40 × 28 × 28), so the input is added back: x + F(x), as in ResNet. Inside F, the same expand, depthwise, gate and project steps.',
    visual: () => effnet().block2,
  },
  {
    layerId: 'avgpool', op: 'average of each map',
    text: 'After a last 1×1 conv to 1,280 maps of 7×7, global average pooling keeps one number per map: how present that feature is in the photo, wherever it is.',
    visual: () => pooledVector(1280, 14),
  },
  fcStep(1280),
], 'The error goes back through the whole network (5.3 million weights). A gate also scales the gradient: a channel turned down to 0.12 sends little back to its filter. Blocks with a skip pass the error through it unchanged too.')

export const examples: WorkedExample[] = [googlenet, resnet18, resnet50, efficientnet]
