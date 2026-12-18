import type { Grid, WorkedExample } from './types'
import { catImage, conv, flatten, gauss, kernels, luminance, mapsVisual, maxPool, mix, relu, rng, softmax } from './synth'

// ---- Reference CNN: a cartoon cat goes through conv → pool ×3 → flatten → linear ×2 ----
// Approximated: hand-made filters stand in for trained ones, so the maps look like real early CNN features.

const CLASSES = ['cat', 'dog', 'fox', 'car', 'plane', 'ship', 'bird', 'horse', 'frog', 'truck']

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

function randomKernel(size: number, r: () => number): number[][] {
  return Array.from({ length: size }, () => Array.from({ length: size }, () => gauss(r) / size))
}

/** Each next layer mixes a few maps of the previous one, then filters them (a cheap stand-in for a conv). */
function nextLayer(prev: Grid[], count: number, k: number, pad: number, seed: number): Grid[] {
  const r = rng(seed)
  return Array.from({ length: count }, () => {
    const w = prev.map(() => (r() < 0.35 ? gauss(r) : 0))
    return relu(conv(mix(prev, w), randomKernel(k, r), 1, pad))
  })
}

const cnn = lazy(() => {
  const img = catImage(128)
  const lum = luminance(img)
  const k7 = (k: number[][]) => conv(conv(lum, k), kernels.blur) // 7×7-ish receptive field
  const [r, g, b] = img
  const c1 = [
    k7(kernels.edgeX), k7(kernels.edgeY), k7(kernels.diag), k7(kernels.antiDiag), k7(kernels.laplace),
    mix([r, b], [1, -1]), mix([g, r], [1, -0.6]), conv(lum, kernels.sharpen),
  ].map(relu)
  const p1 = c1.map((m) => maxPool(m))
  const c2 = nextLayer(p1, 16, 5, 0, 2)
  const p2 = c2.map((m) => maxPool(m))
  const c3 = nextLayer(p2, 16, 3, 0, 3)
  const p3 = c3.map((m) => maxPool(m))
  const flat = flatten(p3)
  const r1 = rng(7)
  const hidden = new Float32Array(512).map((_, i) => Math.max(0, gauss(r1) + 0.4 * flat[(i * 6) % flat.length]))
  const logits = [4.1, 2.3, 1.9, -1, -1.5, -1.2, 0.4, 0.2, -0.3, -1.4]
  return { img, c1, p1, c2, p2, c3, p3, flat, hidden, probs: softmax(logits) }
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
      { layerId: 'c1', text: '64 filters of 7×7 slide over the photo. Each one lights up where it finds its pattern: an edge, a colour blob, a stripe of fur. Padding 3 keeps the size at 128×128.', visual: () => mapsVisual(cnn().c1, 64, '8 of the 64 maps, 128 × 128') },
      { layerId: 'p1', text: 'Max pooling keeps the strongest answer in each 2×2 square: the maps shrink to 64×64 but still say "there was an edge around here".', visual: () => mapsVisual(cnn().p1, 64, '64 × 64') },
      { layerId: 'c2', text: '32 filters of 5×5 combine those 64 maps: edges become corners, eyes, ear tips. No padding, so 4 pixels are lost on each axis (64 → 60).', visual: () => mapsVisual(cnn().c2, 32, '8 of the 32 maps, 60 × 60') },
      { layerId: 'p2', text: 'Pooling again: 30×30. Each value now "sees" a larger part of the original photo.', visual: () => mapsVisual(cnn().p2, 32, '30 × 30') },
      { layerId: 'c3', text: '16 filters of 3×3 look for even bigger parts, such as a whole cat face (30 → 28).', visual: () => mapsVisual(cnn().c3, 16, '8 of the 16 maps, 28 × 28') },
      { layerId: 'p3', text: 'Last pooling: 16 maps of 14×14 that summarise the whole photo.', visual: () => mapsVisual(cnn().p3, 16, '14 × 14') },
      { layerId: 'f', text: 'Flatten lines up the 16×14×14 numbers into one vector of 3 136 values per photo. Nothing is lost, but the next layer no longer knows which values were neighbours: it learns a separate weight for each feature at each position.', visual: () => ({ kind: 'vector', values: cnn().flat, caption: '3 136 values' }) },
      { layerId: 'l1', text: 'A fully connected layer mixes all 3 136 clues into 512 higher-level features. This single layer holds 96 % of the parameters of the network.', visual: () => ({ kind: 'vector', values: cnn().hidden, caption: '512 features' }) },
      { layerId: 'l2', text: 'The last layer turns those 512 features into 10 scores, one per class. A softmax makes them probabilities.', visual: () => ({ kind: 'probs', items: CLASSES.map((label, i) => ({ label, p: cnn().probs[i] })), caption: 'softmax of the 10 scores' }) },
    ],
    output: 'For each of the 16 photos, 10 class scores (logits), turned into probabilities by softmax at inference. The cat gets its highest score on "cat".',
  },
]
