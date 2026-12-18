import type { WorkedExample } from './types'
import { softmax } from './synth'
import { lstmWeights, runLstm, wordVector } from './sequences.synth'

// ---- BiLSTM: a tricky movie review ----
// Approximated: random-weight LSTM cells run for real over the input, so hidden states evolve
// like a recurrent net's, but nothing is trained.

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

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
