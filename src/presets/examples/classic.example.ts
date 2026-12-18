import type { WorkedExample } from './types'
import { conv, flatten, kernels, luminance, mapsVisual, maxPool, mix, relu, rng, softmax } from './synth'
import {
  avgPool, blobTemplate, carImage, crop, dense, dot, handwritten, lazy, mapGrid, mean, randomConv, reluVec, standardize, tanhVec,
} from './classic.synth'

// ---- Classic classifiers: a toy car (CNN classifier), a handwritten 3 (LeNet-5), a handwritten 7 (MLP) ----
// Approximated: hand-made filters and seeded random layers stand in for trained ones; only the shapes and counts are real.

const CIFAR = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
const DIGITS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']

const probsVisual = (labels: string[], p: number[], caption: string) => ({
  kind: 'probs' as const,
  items: labels.map((label, i) => ({ label, p: p[i] })),
  caption,
})

// ---------------------------------------------------------------- CNN classifier: a red toy car
const car = lazy(() => {
  const img = carImage(32)
  const [r, g, b] = img
  const lum = luminance(img)
  const c1 = [
    conv(lum, kernels.edgeX), conv(lum, kernels.edgeY), conv(lum, kernels.diag), conv(lum, kernels.antiDiag),
    conv(lum, kernels.laplace), mix([r, b], [1, -1]), mix([r, g, b], [-0.5, 1, 0.3]), conv(lum, kernels.blur),
  ]
  const bn1 = c1.map(standardize)
  const a1 = bn1.map(relu)
  const p1 = a1.map((m) => maxPool(m))
  const c2 = randomConv(p1, 64, 3, 1, 21).map((m) => relu(standardize(m)))
  const p2 = c2.map((m) => maxPool(m))
  const c3 = randomConv(p2, 128, 3, 1, 22).map((m) => relu(standardize(m)))
  const gap = new Float32Array(c3.map(mean))
  const logits = [0.4, 5.0, -0.3, -1.2, -1.5, -1.3, -2, -1.4, 0.2, 2.9]
  return { img, c1, bn1, a1, p1, c2, p2, c3, gap, probs: softmax(logits) }
})

// ---------------------------------------------------------------- LeNet-5: a handwritten 3
const three = lazy(() => {
  const img = handwritten(3, 32, 5)
  const c1 = [
    conv(img, kernels.edgeX), conv(img, kernels.edgeY), conv(img, kernels.diag), conv(img, kernels.antiDiag),
    conv(img, kernels.laplace), conv(img, kernels.blur),
  ].map((m) => crop(m, 2)) // 5×5 without padding: 32 → 28
  const t1 = c1.map((m) => mapGrid(m, (v) => Math.tanh(v * 0.8)))
  const s2 = t1.map((m) => avgPool(m))
  const c3 = randomConv(s2, 16, 5, 0, 31).map((m) => mapGrid(m, (v) => Math.tanh(v * 1.5)))
  const s4 = c3.map((m) => avgPool(m))
  const flat = flatten(s4)
  const f5 = tanhVec(dense(flat, 120, 32, 1.6))
  const f6 = tanhVec(dense(f5, 84, 33, 1.6))
  const logits = [-1.5, -2.2, -0.8, 5.2, -1.9, 2.4, -1.6, -0.9, 2.1, -0.5]
  return { img, c1, t1, s2, c3, s4, flat, f5, f6, probs: softmax(logits) }
})

// ---------------------------------------------------------------- MLP: a handwritten 7
const seven = lazy(() => {
  const img = handwritten(7, 28, 8)
  const templates = Array.from({ length: 256 }, (_, i) => blobTemplate(28, 400 + i))
  const r = rng(9)
  // Real dot products: how much the digit overlaps each neuron's 28×28 weight template.
  const z1 = new Float32Array(templates.map((t) => 0.35 * dot(t.data, img.data) + (r() - 0.5) * 0.8))
  const h1 = reluVec(z1)
  const z2 = dense(h1, 128, 41, 1.2)
  const h2 = reluVec(z2.map((v) => v - 0.3))
  const logits = [-2, 1.4, 0.9, -0.6, 0.3, -1.1, -1.8, 5.4, -0.2, 2.5]
  return { img, templates, h1, h2, probs: softmax(logits) }
})

export const examples: WorkedExample[] = [
  {
    presetId: 'cnn-classifier',
    title: 'Is this tiny photo a car?',
    input: {
      kind: 'image',
      description: 'A batch of 32 tiny colour photos (CIFAR-10), 32×32 pixels each. Follow one of them: a red toy car, 3 × 32 × 32 numbers.',
      visual: () => ({ kind: 'image', channels: car().img, caption: '3 × 32 × 32' }),
    },
    steps: [
      { layerId: 'conv1', text: '32 filters of 3×3 slide over the photo (896 parameters: 32 × 27 weights + 32 biases). Some answer to edges, one to "red": the car body lights up. Padding 1 keeps 32×32.', visual: () => mapsVisual(car().c1, 32, '8 of the 32 maps, 32 × 32') },
      { layerId: 'bn1', text: 'Batch norm rescales every map to mean 0 and variance 1, so no filter drowns the others. Same shape; only 64 numbers (a scale and a shift per map) are learned.', visual: () => mapsVisual(car().bn1, 32, 'same 32 × 32 maps, rescaled') },
      { layerId: 'relu1', text: 'ReLU sets every negative value to 0. A filter now says "found it" or stays silent, so the maps become sparse.', visual: () => mapsVisual(car().a1, 32, 'negatives removed') },
      { layerId: 'pool1', text: 'Max pooling keeps the strongest answer of each 2×2 square: 32 × 32 becomes 16 × 16 and small shifts of the car stop mattering.', visual: () => mapsVisual(car().p1, 32, '32 maps, 16 × 16') },
      { layerId: 'conv2', text: '64 filters of 3×3 each read all 32 maps at once (18 496 parameters: 64 × 288 weights + 64 biases): edges and colours combine into corners, wheels, windows. Shown after BN + ReLU.', visual: () => mapsVisual(car().c2, 64, '8 of the 64 maps, 16 × 16') },
      { layerId: 'pool2', text: 'Pooling again: 8 × 8. Each pixel now summarises a big chunk of the original photo.', visual: () => mapsVisual(car().p2, 64, '64 maps, 8 × 8') },
      { layerId: 'conv3', text: '128 filters (73 856 parameters) respond to whole parts: "a round wheel at the bottom", "a red box with windows". Shown after BN + ReLU.', visual: () => mapsVisual(car().c3, 128, '8 of the 128 maps, 8 × 8') },
      { layerId: 'gap', text: 'Global average pooling squeezes each of the 128 maps into one number: "how much wheel is in this photo?". Position is gone, only presence is kept.', visual: () => ({ kind: 'vector', values: car().gap, caption: '128 numbers, one per map' }) },
      { layerId: 'fc', text: 'The head multiplies those 128 numbers by a 128 × 10 matrix (1 290 parameters: 1 280 weights + 10 biases). The 10 outputs are class scores (logits); softmax turns them into probabilities. "car" wins, "truck" is the runner-up.', visual: () => probsVisual(CIFAR, car().probs, 'softmax of the 10 scores') },
    ],
    output: 'For each of the 32 photos, 10 class scores (logits), turned into probabilities by softmax at inference. The red toy car gets most of its probability on "car"; "truck" is a distant second.',
  },
  {
    presetId: 'lenet5',
    title: 'Reading a handwritten 3 (LeNet-5)',
    input: {
      kind: 'image',
      description: 'A batch of 16 grayscale digits, 32×32 pixels (a 28×28 digit with a margin). Follow one of them: a handwritten 3, 1 × 32 × 32 numbers.',
      visual: () => ({ kind: 'image', channels: [three().img], caption: '1 × 32 × 32' }),
    },
    steps: [
      { layerId: 'c1', text: '6 filters of 5×5 scan the digit (156 parameters: 6 × 25 weights + 6 biases): vertical strokes, horizontal ones, diagonals, curves. No padding, so 32 × 32 shrinks to 28 × 28.', visual: () => mapsVisual(three().c1, 6, '6 maps, 28 × 28') },
      { layerId: 't1', text: 'Tanh squeezes every value into −1…1: strong matches go near 1, strong mismatches near −1.', visual: () => mapsVisual(three().t1, 6, 'after tanh') },
      { layerId: 's2', text: 'Average pooling over 2×2 blurs and halves the maps: 14 × 14. A pen stroke shifted by one pixel looks the same.', visual: () => mapsVisual(three().s2, 6, '6 maps, 14 × 14') },
      { layerId: 'c3', text: '16 filters of 5×5 read all 6 maps (2 416 parameters) and find pieces of a digit: an upper arc, a junction in the middle. 14 → 10. Shown after tanh.', visual: () => mapsVisual(three().c3, 16, '8 of the 16 maps, 10 × 10') },
      { layerId: 's4', text: 'Pooling again: 16 maps of 5 × 5. The whole digit now fits in a tiny grid.', visual: () => mapsVisual(three().s4, 16, '8 of the 16 maps, 5 × 5') },
      { layerId: 'flatten', text: 'Flatten lines the 16 × 5 × 5 numbers up into one vector of 400 values. The image part of the network ends here.', visual: () => ({ kind: 'vector', values: three().flat, caption: '400 values' }) },
      { layerId: 'f5', text: '120 neurons each look at all 400 values (48 120 parameters, 78 % of the whole network) and mix them into higher-level features. Shown after tanh.', visual: () => ({ kind: 'vector', values: three().f5, caption: '120 features' }) },
      { layerId: 'f6', text: 'A second dense layer compresses them into 84 features (10 164 parameters), the last summary before the verdict. Shown after tanh.', visual: () => ({ kind: 'vector', values: three().f6, caption: '84 features' }) },
      { layerId: 'out', text: '10 scores, one per digit (850 parameters); the raw scores are logits and softmax turns them into probabilities. "3" wins; "5" and "8" get a little, they share its curves.', visual: () => probsVisual(DIGITS, three().probs, 'softmax of the 10 scores') },
    ],
    output: 'For each of the 16 digits, 10 class scores (logits), turned into probabilities by softmax at inference. The handwritten 3 gets its highest score on "3", with "5" and "8" as distant second choices.',
  },
  {
    presetId: 'mlp',
    title: 'Reading a handwritten 7 with dense layers only',
    input: {
      kind: 'image',
      description: 'A batch of 64 digits, each unrolled into one row of 784 numbers (28×28 pixels, line after line). Follow one of them: a handwritten 7.',
      visual: () => ({ kind: 'image', channels: [seven().img], caption: '28 × 28 = 784 pixels, read as one row' }),
    },
    steps: [
      { layerId: 'fc1', text: '256 neurons, each with its own 784 weights and 1 bias: 256 × 784 weights + 256 biases = 200 960 parameters. Drawn as 28 × 28, the weights of a neuron are a template: its output is how much the 7 overlaps it.', visual: () => mapsVisual(seven().templates, 256, '8 of the 256 weight templates (red = positive, pale = negative)') },
      { layerId: 'relu1', text: 'ReLU keeps only positive matches: about half of the 256 neurons stay silent for this 7. (Dropout would mute half at random while training, and does nothing here.)', visual: () => ({ kind: 'vector', values: seven().h1, caption: '256 values, many exactly 0' }) },
      { layerId: 'fc2', text: '128 neurons now look at those 256 values (32 896 parameters). They no longer see pixels, only combinations: "a bar on top plus a long diagonal". Shown after ReLU.', visual: () => ({ kind: 'vector', values: seven().h2, caption: '128 features' }) },
      { layerId: 'fc3', text: '10 neurons, one per digit (1 290 parameters), each add up the features it cares about. These scores are logits; softmax turns them into probabilities: "7" wins, "9" and "1" trail.', visual: () => probsVisual(DIGITS, seven().probs, 'softmax of the 10 scores') },
    ],
    output: 'For each of the 64 digits, 10 class scores (logits), turned into probabilities by softmax at inference. The handwritten 7 gets its highest score on "7"; "9" and "1" are the nearest look-alikes.',
  },
]
