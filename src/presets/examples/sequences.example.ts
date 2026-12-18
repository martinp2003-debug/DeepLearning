import type { Grid, Visual, WorkedExample } from './types'
import { grid, rng, gauss, softmax } from './synth'
import { lstmWeights, runLstm, statesImage, toSteps, wordVector } from './sequences.synth'

// ---- Sequence presets: a wrist-sensor recording (stacked LSTM) and a movie review (BiLSTM) ----
// Approximated: random-weight LSTM cells run for real over the input, so hidden states evolve
// like a recurrent net's, but nothing is trained.

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

const gray = (g: Grid, caption: string): Visual => ({ kind: 'image', channels: [g], caption })

// ---------- Stacked LSTM: "what is this person doing?" ----------

const ACTIVITIES = ['walking', 'running', 'sitting', 'standing', 'cycling', 'stairs up', 'stairs down', 'lying', 'jumping', 'driving']

const sensor = lazy(() => {
  const T = 50
  const r = rng(11)
  // 16 channels: accelerometer xyz, gyroscope xyz, magnetometer xyz, 7 derived/other. Walking ≈ a 10-step gait cycle.
  const amp = Array.from({ length: 16 }, (_, c) => (c < 6 ? 1 : 0.35) * (0.6 + r()))
  const phase = Array.from({ length: 16 }, () => r() * Math.PI * 2)
  const drift = Array.from({ length: 16 }, () => gauss(r) * 0.3)
  const x = grid(T, 16, (t, c) => {
    const gait = Math.sin((2 * Math.PI * t) / 10 + phase[c]) + 0.4 * Math.sin((4 * Math.PI * t) / 10 + 2 * phase[c])
    return amp[c] * gait + drift[c] + 0.25 * gauss(r)
  })
  const l0 = lstmWeights(16, 128, 21, 0)
  const l1 = lstmWeights(128, 128, 22, 1.5)
  const h0 = runLstm(l0, toSteps(x))
  const h1 = runLstm(l1, h0)
  const last = h1[T - 1]
  const logits = [4.2, 1.6, -0.5, -0.2, 0.9, 1.9, 1.7, -1.4, 0.3, -1.1]
  return { x, h0, h1, last, probs: softmax(logits) }
})

// ---------- BiLSTM: a tricky movie review ----------

const REVIEW = ['I', 'expected', 'a', 'boring', 'movie', 'but', 'it', 'was', 'not', 'bad', 'at', 'all', 'actually', 'great']
const SENTIMENT: Record<string, number> = { boring: -1, not: -0.2, bad: -0.9, great: 1, actually: 0.3, but: 0.2, expected: 0.1 }

const review = lazy(() => {
  const emb = REVIEW.map((w) => wordVector(w, 128, SENTIMENT[w] ?? 0))
  const fw = runLstm(lstmWeights(128, 64, 31, 1), emb)
  const bw = runLstm(lstmWeights(128, 64, 32, 1), emb, true)
  return { emb, fwLast: fw[fw.length - 1], bwFirst: bw[0], probs: softmax([-2.1, 0.7]) }
})

export const examples: WorkedExample[] = [
  {
    presetId: 'lstm-stacked',
    title: 'What is this person doing? (wrist sensor)',
    input: {
      kind: 'sequence',
      description: 'A batch of 32 recordings: 50 time steps of 16 sensor readings (accelerometer, gyroscope…). Follow one: someone walking, the gait repeats every ~10 steps.',
      visual: () => gray(sensor().x, '16 readings × 50 steps (rows: sensors, columns: time)'),
    },
    steps: [
      {
        layerId: 'lstm',
        part: 'layer 0',
        shape: [32, 50, 128],
        text: 'Layer 0 reads the 16 sensor values step by step and updates a 128-number memory each time. It keeps all 50 states: they are the input of layer 1. Its W_ih is (512, 16).',
        visual: () => gray(statesImage(sensor().h0), 'layer 0: 128 units × 50 steps, all passed up to layer 1'),
      },
      {
        layerId: 'lstm',
        part: 'layer 1',
        text: 'Layer 1 reads layer 0\u2019s 50 states, not the raw sensors: its W_ih is (512, 128). Its states are smoother and more abstract. Only its last state (t = 50) leaves the layer.',
        visual: () => gray(statesImage(sensor().h1, 5), 'layer 1: 128 units × 50 steps, then the kept last state (right)'),
      },
      {
        layerId: 'fc',
        text: 'The linear layer turns the 128-number summary of the whole recording into 10 scores. The repeating gait pattern is what makes "walking" win.',
        visual: () => ({ kind: 'probs', items: ACTIVITIES.map((label, i) => ({ label, p: sensor().probs[i] })), caption: 'softmax of the 10 scores' }),
      },
    ],
    output: 'For each of the 32 recordings, 10 activity scores. Our recording is classified as "walking".',
  },
  {
    presetId: 'bilstm',
    title: '"Not bad at all, actually great": positive or negative?',
    input: {
      kind: 'text',
      description: 'A batch of 32 reviews, each 100 token ids long (short ones padded). Follow one: "I expected a boring movie but it was not bad at all, actually great", 14 tokens.',
      visual: () => ({ kind: 'tokens', tokens: REVIEW, caption: '14 tokens, then 86 padding ids up to 100' }),
    },
    steps: [
      {
        layerId: 'embedding',
        text: 'Each token id looks up its own row in a 10 000 × 128 table: 14 vectors of 128 numbers. Words with similar feelings ("bad", "boring") get similar vectors. Padding maps to zeros.',
        visual: () => ({
          kind: 'vectors',
          rows: [
            ...REVIEW.map((label, i) => ({ label, values: review().emb[i] })),
            { label: '<pad> ×86', values: new Float32Array(128) },
          ],
          caption: '128 numbers per token',
        }),
      },
      {
        layerId: 'bilstm',
        text: 'One LSTM reads left to right, another right to left, each ending with 64 numbers. Reading "not bad" in context, then "great", flips the meaning of "boring". Both are concatenated: 128.',
        visual: () => ({
          kind: 'vectors',
          rows: [
            { label: '→ forward (ends at "great")', values: review().fwLast },
            { label: '← backward (ends at "I")', values: review().bwFirst },
          ],
          caption: '64 + 64 = 128 numbers kept',
        }),
      },
      {
        layerId: 'fc',
        text: 'A linear layer turns the 128 numbers into 2 scores. Positive wins clearly, despite "boring" and "bad".',
        visual: () => ({ kind: 'probs', items: [{ label: 'negative', p: review().probs[0] }, { label: 'positive', p: review().probs[1] }], caption: 'softmax of the 2 scores' }),
      },
    ],
    output: 'For each review, 2 class scores (logits, negative / positive), turned into probabilities by softmax at inference. This one is positive with ~94 % once softmaxed.',
  },
]
