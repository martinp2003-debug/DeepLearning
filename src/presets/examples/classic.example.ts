import type { Grid, Panel, Visual, WorkedExample } from './types'
import { conv, digitImage, flatten, kernels, mix, rng, softmax } from './synth'
import {
  avgPool, blobKernel, blobTemplate, convFull, cutout, dense, dot, gabor, handwritten, lazy, mapGrid, poolZoom, reluVec, tanhVec,
} from './classic.synth'

// ---- Classic classifiers: a handwritten 3 (LeNet-5) and a handwritten 7 (MLP) ----
// Approximated: hand-made filters and seeded random layers stand in for trained ones; only the shapes and counts are real.

const DIGITS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']

const probsVisual = (p: number[], target: string, caption: string): Visual => ({
  kind: 'probs',
  items: DIGITS.map((label, i) => ({ label, p: p[i] })),
  target,
  caption,
})
const maps = (gs: Grid[], total: number, caption: string): Visual => ({ kind: 'maps', maps: gs, total, caption })
const pct = (p: number) => `${(p * 100).toFixed(0)}%`

// ---------------------------------------------------------------- LeNet-5: a handwritten 3
const LENET_LOGITS = [-1.5, -2.2, -0.8, 5.2, -1.9, 2.4, -1.6, -0.9, 2.1, -0.5] // illustrative scores
const LENET_PROBS = softmax(LENET_LOGITS)

const three = lazy(() => {
  const img = handwritten(3, 32, 5)
  // Six real 5×5 filters, no padding: 32 → 28. Vertical, horizontal, two diagonals, bright strokes, the opposite vertical edge.
  const filters = [gabor(5, 0), gabor(5, Math.PI / 2), gabor(5, Math.PI / 4), gabor(5, -Math.PI / 4), blobKernel(5), gabor(5, Math.PI)]
  const c1 = filters.map((k) => conv(img, k, 1, 0))
  const t1 = c1.map((m) => mapGrid(m, (v) => Math.tanh(v * 2.5)))
  const s2 = t1.map((m) => avgPool(m))
  const c3 = convFull(s2, 16, 5, 31).map((m) => mapGrid(m, (v) => Math.tanh(v * 1.5)))
  const s4 = c3.map((m) => avgPool(m))
  const flat = flatten(s4)
  const f5 = tanhVec(dense(flat, 120, 32, 1.6))
  const f6 = tanhVec(dense(f5, 84, 33, 1.6))
  return { img, c1, t1, s2, c3, s4, flat, f5, f6 }
})

// ---------------------------------------------------------------- MLP: a handwritten 7
const MLP_LOGITS = [-2, 1.4, 0.9, -0.6, 0.3, -1.1, -1.8, 5.4, -0.2, 2.5] // illustrative scores
const MLP_PROBS = softmax(MLP_LOGITS)

/** A weight picture made of strokes: + where digit `up` is drawn, − where digit `down` is. Scaled to ±1. */
function strokeWeights(up: number, down: number, penalty: number): Grid {
  const soft = (g: Grid) => conv(g, kernels.blur)
  const w = mix([soft(digitImage(up)), soft(digitImage(down))], [1, -penalty])
  const peak = Math.max(...w.data.map(Math.abs)) || 1
  return mapGrid(w, (v) => v / peak)
}

const seven = lazy(() => {
  const img = handwritten(7, 28, 8)
  // Three neurons drawn by hand (a 7-like bar and diagonal, a 4-like shape, a vertical bar); the other 253 are random blobs.
  const drawn = [strokeWeights(7, 4, 0.7), strokeWeights(4, 7, 1), strokeWeights(1, 0, 0.4)]
  const templates = [...drawn, ...Array.from({ length: 253 }, (_, i) => blobTemplate(28, 400 + i))]
  const r = rng(9)
  // Real dot products: how much the digit overlaps each neuron's 28×28 weight picture.
  const z1 = new Float32Array(templates.map((t, i) => 0.35 * dot(t.data, img.data) + (i < 3 ? 0 : (r() - 0.5) * 0.8)))
  const h1 = reluVec(z1)
  const h2 = reluVec(dense(h1, 128, 41, 1.2).map((v) => v - 0.3))
  return { img, drawn, templates, z1, h1, h2 }
})

/** One neuron: its weights drawn over the digit (orange: positive, blue: negative), as in "which pixels vote for it". */
function neuronView(i: number, label: string): Panel {
  const { img, templates, z1 } = seven()
  const peak = Math.max(...templates[i].data.map(Math.abs)) || 1
  const side = (sign: number) => mapGrid(templates[i], (v) => Math.max(0, sign * v) / peak)
  return {
    label: `${label} ${z1[i] >= 0 ? '+' : '−'}${Math.abs(z1[i]).toFixed(1)}`,
    visual: { kind: 'overlay', base: [img], regions: [{ mask: side(1), style: 'ink', tone: 'orange' }, { mask: side(-1), style: 'ink', tone: 'blue' }] },
  }
}

/** Pooling zoom on the top bar of the 3: bright strokes of the map that answers to them. */
const lenetPool = lazy(() => poolZoom(three().t1[4], 6, 2, 12, 2, (g) => avgPool(g), 'average'))

export const examples: WorkedExample[] = [
  {
    presetId: 'lenet5',
    title: 'Reading a handwritten 3 (LeNet-5)',
    input: {
      kind: 'image',
      description: 'A batch of 16 grayscale digits, 32×32 pixels (a 28×28 digit with a margin). Follow one of them: a handwritten 3, 1 × 32 × 32 numbers.',
      visual: () => ({ kind: 'image', channels: [three().img], caption: '1 × 32 × 32' }),
    },
    steps: [
      {
        layerId: 'c1', op: '5×5 conv, 6 filters',
        text: '6 filters of 5×5 scan the digit (156 parameters: 6 × 25 weights + 6 biases). Each map shows where one stroke direction is. No padding, so 32×32 becomes 28×28.',
        before: () => ({
          kind: 'overlay', base: [cutout(three().img, 6, 2, 16)],
          boxes: [{ x: 0.1, y: 0.16, w: 5 / 16, h: 5 / 16, tone: 'orange' }],
          caption: 'zoom on the top bar: a 5×5 window',
        }),
        visual: () => maps(three().c1, 6, '6 maps, 28 × 28'),
      },
      {
        layerId: 't1', op: 'tanh',
        text: 'Tanh squeezes every value into −1…1: a strong match goes near 1, a strong mismatch near −1. Same maps, tamer values.',
        visual: () => maps(three().t1, 6, 'after tanh'),
      },
      {
        layerId: 's2', op: '2×2 average pool',
        text: 'Average pooling takes the mean of each 2×2 square. Zoomed on the top bar, 12×12 pixels become 6×6, a blurrier stroke: a stroke shifted by one pixel looks almost the same. All maps: 28×28 → 14×14.',
        visual: lenetPool,
      },
      {
        layerId: 'c3', op: '5×5 conv, 16 filters',
        text: '16 filters of 5×5 read all 6 maps at once (2,416 parameters: 16 × 6 × 25 weights + 16 biases) and find pieces of a digit. One value sees 14×14 pixels. 10×10 maps, shown after tanh.',
        before: () => maps(three().s2, 6, '6 maps, 14 × 14'),
        visual: () => maps(three().c3.slice(0, 8), 16, '8 of the 16 maps, 10 × 10'),
      },
      {
        layerId: 's4', op: '2×2 average pool',
        text: 'Pooling again: 16 maps of 5×5. The whole digit fits in a tiny grid, and each value sees 16×16 pixels, half of the digit.',
        before: () => maps(three().c3.slice(0, 8), 16, '8 of the 16 maps, 10 × 10'),
        visual: () => maps(three().s4.slice(0, 8), 16, '8 of the 16 maps, 5 × 5'),
      },
      {
        layerId: 'flatten', op: 'flatten',
        text: 'Flatten lines the 16×5×5 numbers up into one vector of 400 values. The image part of the network ends here.',
        visual: () => ({ kind: 'vector', values: three().flat, caption: '400 values, map after map' }),
      },
      {
        layerId: 'f5', op: '400 → 120, tanh',
        text: '120 neurons each look at all 400 values (48,120 parameters, 78% of the whole network) and mix them into higher-level features. Shown after tanh.',
        visual: () => ({ kind: 'vector', values: three().f5, caption: '120 features' }),
      },
      {
        layerId: 'f6', op: '120 → 84, tanh',
        text: 'A second dense layer compresses them into 84 features (10,164 parameters: 120 × 84 + 84), the last summary before the verdict. Shown after tanh.',
        visual: () => ({ kind: 'vector', values: three().f6, caption: '84 features' }),
      },
      {
        layerId: 'out', op: '84 → 10, softmax',
        text: '10 scores, one per digit (850 parameters). Softmax turns these raw scores (logits) into probabilities: “3” wins, and “5” and “8” get a little because they share its curves. Demo values.',
        visual: () => probsVisual(LENET_PROBS, '3', 'softmax of the 10 scores'),
      },
    ],
    training: {
      text: `The right answer is “3”. The network gave it ${pct(LENET_PROBS[3])}, so the loss is −ln ${LENET_PROBS[3].toFixed(2)} = ${(-Math.log(LENET_PROBS[3])).toFixed(2)}. It is 0 at 100%, and grows fast as the “3” gets less.`,
      visual: () => probsVisual(LENET_PROBS, '3', 'prediction, and the right answer'),
      backprop: 'The error goes back from the output layer to the digit. The three dense layers hold 59,134 of the 61,706 weights. The chain rule gives each weight its own gradient. Tanh scales the gradient by 1 − tanh², and pooling spreads it equally over each 2×2 square.',
    },
    output: 'For each of the 16 digits, 10 class scores (logits), turned into probabilities by softmax at inference. The handwritten 3 gets its highest score on “3”, with “5” and “8” as distant second choices.',
  },
  {
    presetId: 'mlp',
    title: 'Reading a handwritten 7 with dense layers only',
    input: {
      kind: 'image',
      description: 'A batch of 64 digits, each unrolled into one row of 784 numbers (28×28 pixels, line after line). Follow one of them: a handwritten 7.',
      visual: () => ({ kind: 'image', channels: [seven().img], caption: '28 × 28 = 784 pixels' }),
    },
    steps: [
      {
        layerId: 'fc1', op: '784 → 256',
        text: 'The digit is unrolled into 784 numbers, row after row. Each of 256 neurons has 784 weights + 1 bias (200,960 parameters). Drawn as 28×28, weights show which pixels vote for (orange) or against (blue) the neuron.',
        before: () => ({ kind: 'vector', values: seven().img.data, caption: 'the 7 as 784 numbers: row 1, row 2…' }),
        visual: () => ({
          kind: 'strip',
          frames: [neuronView(0, '7-like'), neuronView(1, '4-like'), neuronView(2, 'bar')],
          caption: '3 of 256 neurons · number: z = Σ weight × pixel',
        }),
      },
      {
        layerId: 'relu1', op: 'ReLU',
        text: 'ReLU keeps only positive sums: the others become exactly 0, and those neurons stay silent for this 7. (Dropout would mute half at random while training, and does nothing here.)',
        before: () => ({ kind: 'vector', values: seven().z1, caption: '256 sums z, before ReLU' }),
        visual: () => ({ kind: 'vector', values: seven().h1, caption: '256 values, many exactly 0' }),
      },
      {
        layerId: 'fc2', op: '256 → 128, ReLU',
        text: '128 neurons now look at those 256 values (32,896 parameters: 256 × 128 + 128). They no longer see pixels, only combinations of the first features. Shown after ReLU.',
        visual: () => ({ kind: 'vector', values: seven().h2, caption: '128 features' }),
      },
      {
        layerId: 'fc3', op: '128 → 10, softmax',
        text: '10 neurons, one per digit (1,290 parameters), add up the features each one cares about. Softmax turns these scores (logits) into probabilities: “7” wins, “9” and “1” trail. Demo values.',
        visual: () => probsVisual(MLP_PROBS, '7', 'softmax of the 10 scores'),
      },
    ],
    training: {
      text: `The right answer is “7”. The network gave it ${pct(MLP_PROBS[7])}, so the loss is −ln ${MLP_PROBS[7].toFixed(2)} = ${(-Math.log(MLP_PROBS[7])).toFixed(2)}. It is 0 at 100%, and grows fast as the “7” gets less.`,
      visual: () => probsVisual(MLP_PROBS, '7', 'prediction, and the right answer'),
      backprop: 'The error goes back through all three layers (235,146 weights). ReLU lets it through only the neurons that were active for this 7. In fc1, each weight picture shifts a little towards the pixels of a 7 or away from them.',
    },
    output: 'For each of the 64 digits, 10 class scores (logits), turned into probabilities by softmax at inference. The handwritten 7 gets its highest score on “7”; “9” and “1” are the nearest look-alikes.',
  },
]
