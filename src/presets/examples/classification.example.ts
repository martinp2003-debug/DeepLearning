import type { Grid, Visual, WorkedExample } from './types'
import { catImage, conv, flatten, gauss, luminance, maxPool, mix, relu, rng, softmax } from './synth'
import { blobKernel, both, boxKernel, gabor, lazy, negate, cutout, poolZoom, unit } from './classic.synth'

// ---- Reference CNN: a cartoon cat goes through conv → pool ×3 → flatten → linear ×2 ----
// Approximated: hand-made filters stand in for trained ones, so the maps look like real early CNN features.
// Only the maps that are drawn are computed; the sizes and counts quoted in the texts are the real ones.

const CLASSES = ['cat', 'dog', 'fox', 'car', 'plane', 'ship', 'bird', 'horse', 'frog', 'truck']
const LOGITS = [4.1, 2.3, 1.9, -1, -1.5, -1.2, 0.4, 0.2, -0.3, -1.4] // illustrative scores
const PROBS = softmax(LOGITS)
const probsVisual = (): Visual => ({ kind: 'probs', items: CLASSES.map((label, i) => ({ label, p: PROBS[i] })), target: 'cat', caption: 'softmax of the 10 scores' })

const cnn = lazy(() => {
  const img = catImage(128)
  const lum = luminance(img)
  const [r, g, b] = img
  const pos = (m: Grid) => relu(m)
  const edge = (theta: number) => pos(conv(lum, gabor(7, theta)))
  const colour = (w: number[]) => pos(conv(mix([r, g, b], w), boxKernel(7)))
  // 8 of the 64 first filters: four edge directions, dark spots, orange, blue, an edge of the opposite sign.
  const c1 = [
    edge(0), edge(Math.PI / 2), edge(Math.PI / 4), edge(-Math.PI / 4),
    pos(conv(lum, negate(blobKernel(7)))), colour([1, 0, -1]), colour([-1, 0, 1]), edge(Math.PI),
  ]
  const p1 = c1.map((m) => maxPool(m))
  // Each 5×5 filter reads a few pooled maps: where two patterns meet, a corner or an eye appears.
  const smooth = (m: Grid) => pos(conv(m, boxKernel(5), 1, 0))
  const [v, h, d1, d2, spot, orange, blue, v2] = p1
  const outline = mix([v, h, d1, d2], [1, 1, 1, 1])
  const c2 = [
    smooth(both(v, v2, 0.5)), smooth(both(d1, d2, 0.6)), smooth(both(spot, v2, 0.6)), smooth(h),
    smooth(both(orange, outline, 0.7)), pos(conv(v, gabor(5, 0), 1, 0)), smooth(blue), smooth(both(d2, spot, 0.6)),
  ]
  const p2 = c2.map((m) => maxPool(m))
  const smooth3 = (m: Grid) => pos(conv(m, boxKernel(3), 1, 0))
  const [e0, e1, e2, e3, e4, e5, e6, e7] = p2
  const c3 = [
    smooth3(both(e2, e0, 0.55)), smooth3(both(e1, e4, 0.6)), smooth3(both(e0, e5, 0.6)), smooth3(both(e3, e4, 0.6)),
    smooth3(both(e2, e7, 0.6)), smooth3(both(e4, e6, 0.6)), smooth3(both(e1, e7, 0.6)), smooth3(both(e0, e3, 0.6)),
  ]
  // The other 8 of the 16 maps are not drawn, but they are in the vector that comes next.
  const r2 = rng(3)
  const extra = Array.from({ length: 8 }, () => smooth3(mix(p2, p2.map(() => (r2() < 0.4 ? r2() : 0)))))
  const p3 = [...c3, ...extra].map((m) => maxPool(m))
  const flat = flatten(p3)
  // 512 neurons, each adding up a seeded sample of 96 of the 3,136 values (a full layer would be 1.6 M weights).
  const r3 = rng(7)
  const hidden = new Float32Array(512).map(() => {
    let sum = 0
    for (let k = 0; k < 96; k++) sum += gauss(r3) * flat[Math.floor(r3() * flat.length)]
    return sum / 10
  })
  return { img, lum, c1, p1, c2, p2, c3, p3, flat, hidden }
})

const maps = (gs: Grid[], total: number, caption: string): Visual => ({ kind: 'maps', maps: gs, total, caption })

/** Pooling, zoomed on the left eye and the ear next to it. */
const poolView = lazy(() => poolZoom(unit(cnn().c1[4]), 40, 52, 16, 2, (g) => maxPool(g), 'max'))

/** Where the strongest response of a map is, in photo pixels (see the receptive field arithmetic in the c3 text). */
function strongest(m: Grid, jump: number, first: number): [number, number] {
  let best = 0
  m.data.forEach((v, i) => { if (v > m.data[best]) best = i })
  return [first + jump * (best % m.w), first + jump * Math.floor(best / m.w)]
}

const faceView = lazy((): Visual => {
  const { img, c3 } = cnn()
  const heat = unit(c3[0])
  // c3 value (i, j) is centred on photo pixel 4i + 9.5: it sees 26 × 26 pixels.
  const [cx, cy] = strongest(heat, 4, 9.5)
  const side = 26 / 128
  return {
    kind: 'overlay', base: img, lattice: { cols: heat.w, rows: heat.h, heat },
    boxes: [{ x: Math.max(0, Math.min(1 - side, cx / 128 - side / 2)), y: Math.max(0, Math.min(1 - side, cy / 128 - side / 2)), w: side, h: side, label: 'sees 26×26', tone: 'orange' }],
    caption: 'violet: one map of 16 · box: what one value sees',
  }
})

export const examples: WorkedExample[] = [
  {
    presetId: 'reference-cnn',
    title: 'Is it a cat?',
    input: {
      kind: 'image',
      description: 'A batch of 16 colour photos, 128×128 pixels each. Follow one of them, a cat: 3 channels (red, green, blue) of 128×128 numbers.',
      visual: () => ({ kind: 'image', channels: cnn().img, caption: '3 × 128 × 128' }),
    },
    steps: [
      {
        layerId: 'c1', op: '7×7 conv, 64 filters',
        text: 'Each filter (7×7×3 weights) slides over the photo: at every position it multiplies the 7×7 window by its weights and adds them up. Padding 3 keeps 128×128. Eight of the 64 maps are shown.',
        before: () => ({
          kind: 'overlay', base: cnn().img.map((c) => cutout(c, 37, 52, 24)),
          boxes: [{ x: 0.046, y: 0.354, w: 7 / 24, h: 7 / 24, tone: 'orange' }],
          caption: 'zoom on the left eye: a 7×7 window',
        }),
        visual: () => maps(cnn().c1, 64, '8 of the 64 maps, 128 × 128'),
      },
      {
        layerId: 'p1', op: '2×2 max pool',
        text: 'Max pooling keeps the strongest value of each 2×2 square. Zoomed on the left eye, 16×16 pixels become 8×8 coarser ones, with the edges still there. All 64 maps go from 128×128 to 64×64.',
        visual: poolView,
      },
      {
        layerId: 'c2', op: '5×5 conv, 32 filters',
        text: '32 filters of 5×5 read the 64 maps together and combine edges into corners, spots and outlines. One value now sees 16×16 pixels of the photo. No padding: 64 → 60.',
        before: () => maps(cnn().p1, 64, '8 of the 64 maps, 64 × 64'),
        visual: () => maps(cnn().c2, 32, '8 of the 32 maps, 60 × 60'),
      },
      {
        layerId: 'p2', op: '2×2 max pool',
        text: 'Pooling again: 60×60 becomes 30×30. A value now summarises 18×18 pixels, and shifting the cat by a pixel or two changes almost nothing.',
        visual: () => maps(cnn().p2, 32, '8 of the 32 maps, 30 × 30'),
      },
      {
        layerId: 'c3', op: '3×3 conv, 16 filters',
        text: '16 filters of 3×3 combine those parts again (30 → 28). One value now sees 26×26 pixels, about an eye with its brow. Violet cells: where one map responds.',
        before: () => maps(cnn().p2, 32, '8 of the 32 maps, 30 × 30'),
        visual: () => faceView(),
      },
      {
        layerId: 'p3', op: '2×2 max pool',
        text: 'Last pooling: 28×28 becomes 14×14. The photo is now 16 small maps, and each value summarises 30×30 pixels, nearly a quarter of the photo’s width.',
        before: () => maps(cnn().c3, 16, '8 of the 16 maps, 28 × 28'),
        visual: () => maps(cnn().p3.slice(0, 8), 16, '8 of the 16 maps, 14 × 14'),
      },
      {
        layerId: 'f', op: 'flatten',
        text: 'Flatten lines up the 16×14×14 numbers into one vector of 3,136 values. Nothing is lost, but neighbours are no longer next to each other: the next layer learns one weight per value.',
        visual: () => ({ kind: 'vector', values: cnn().flat, caption: '3,136 values, map after map' }),
      },
      {
        layerId: 'l1', op: '3,136 → 512',
        text: 'Each of 512 neurons multiplies all 3,136 values by its own weights and adds them. This one layer holds 1.6 million of the network’s 1.68 million parameters.',
        visual: () => ({ kind: 'vector', values: cnn().hidden, caption: '512 features' }),
      },
      {
        layerId: 'l2', op: '512 → 10, softmax',
        text: 'The last layer turns the 512 features into 10 scores, one per class, and softmax makes them probabilities. The scores here are made up for the demo; “cat” gets the most.',
        visual: probsVisual,
      },
    ],
    training: {
      text: `The right answer is “cat”. The network gave it ${(PROBS[0] * 100).toFixed(0)}%, so the loss is −ln ${PROBS[0].toFixed(2)} = ${(-Math.log(PROBS[0])).toFixed(2)}. It would be 0 at 100%, and grows fast when the cat gets a low score.`,
      visual: probsVisual,
      backprop: 'The error goes back from the last dense layer to the photo. The first dense layer holds 96% of the weights. The chain rule gives each dense weight and filter its own gradient. Pooling and flatten have no weights: max pooling sends the gradient only to the winner of each square.',
    },
    output: 'For each of the 16 photos, 10 class scores (logits), turned into probabilities by softmax at inference. The cat gets its highest score on “cat”.',
  },
]
