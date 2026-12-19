import type { WorkedExample } from './types'
import { softmax } from './synth'
import { lstmWeights, runLstm, wordVector } from './sequences.synth'

// ---- BiLSTM: "Not bad at all, really great" ----
// Approximated: the LSTM cells have random weights and really run over the input (the 128 kept numbers);
// the per-word opinions drawn in the diagram are illustrative, not read from a trained network.

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

const REVIEW = ['Not', 'bad', 'at', 'all', ',', 'really', 'great']
const SENTIMENT: Record<string, number> = { not: -0.2, bad: -0.9, all: 0.1, really: 0.4, great: 1 }
// What each direction believes once it has read word i (-1 = negative, 1 = positive).
// Forward: "Not" alone is unclear, "bad" after "Not" turns positive. Backward: "bad" is read before "Not".
const FORWARD = [-0.2, 0.35, 0.4, 0.5, 0.5, 0.65, 0.9]
const BACKWARD = [0.35, -0.35, 0.6, 0.7, 0.75, 0.85, 0.9]
const PAD = 100 - REVIEW.length

const review = lazy(() => {
  const emb = REVIEW.map((w) => wordVector(w, 128, SENTIMENT[w.toLowerCase()] ?? 0))
  const fw = runLstm(lstmWeights(128, 64, 31, 1), emb)
  const bw = runLstm(lstmWeights(128, 64, 32, 1), emb, true)
  const kept = new Float32Array(128)
  kept.set(fw[fw.length - 1])
  kept.set(bw[0], 64)
  return { emb, kept, probs: softmax([-2.1, 0.7]) }
})

const LABELS = ['negative', 'positive']
const scores = () => ({ kind: 'probs' as const, items: LABELS.map((label, i) => ({ label, p: review().probs[i] })), target: 'positive', caption: 'softmax of the 2 scores' })

export const examples: WorkedExample[] = [
  {
    presetId: 'bilstm',
    title: '"Not bad at all, really great": positive or negative?',
    input: {
      kind: 'text',
      description: `A batch of 32 reviews, each 100 token ids long (short ones padded). Follow one: "Not bad at all, really great", 7 tokens then ${PAD} padding ids.`,
      visual: () => ({ kind: 'tokens', tokens: REVIEW, caption: `7 tokens, then ${PAD} padding ids up to 100` }),
    },
    steps: [
      {
        layerId: 'embedding',
        op: 'table lookup, 128 numbers',
        text: 'Each token id picks its own row in a 10 000 × 128 table, so 7 words become 7 vectors of 128 numbers. "bad" and "great" get opposite signs in the first numbers. The illustration uses zeros for padding.',
        visual: () => ({
          kind: 'vectors',
          rows: [
            ...REVIEW.map((label, i) => ({ label, values: review().emb[i] })),
            { label: `<pad> ×${PAD}`, values: new Float32Array(128) },
          ],
          caption: '128 numbers per token',
        }),
      },
      {
        layerId: 'bilstm',
        op: 'two LSTMs, 64 + 64',
        text: 'The two LSTMs read the 7 valid tokens in opposite directions and return 64 values each. The preset shows the padded batch. A real PyTorch model can use lengths and packed sequences to skip padding.',
        visual: () => ({
          kind: 'flow',
          diagram: 'bidirectional',
          tokens: REVIEW,
          forward: FORWARD,
          backward: BACKWARD,
          link: { from: 0, to: 1, label: '"Not" flips "bad"' },
          verdict: { label: 'positive', p: review().probs[1] },
          caption: '7 valid steps shown per direction · padding excluded',
        }),
      },
      {
        layerId: 'fc',
        op: 'Linear 128 → 2',
        text: 'Only two states are kept: the forward one after "great" (64) and the backward one after "Not" (64), joined into 128 numbers. A linear layer turns them into 2 scores: positive wins.',
        before: () => ({ kind: 'vector', values: review().kept, caption: 'forward end (64) + backward end (64)' }),
        visual: scores,
      },
    ],
    training: {
      text: 'The right answer is "positive". Cross-entropy is −ln of the probability given to it: −ln 0.94 ≈ 0.06, a small loss. At 5 % it would be about 3.',
      op: 'cross-entropy',
      visual: scores,
      backprop: 'The error goes back through the Linear layer, splits into the forward and backward halves, and travels back through all 7 steps of each LSTM. It reaches the embedding rows of these 7 words only.',
    },
    output: 'For each review, 2 class scores (logits, negative / positive), turned into probabilities by softmax at inference. This one is positive with about 94 %.',
  },
]
