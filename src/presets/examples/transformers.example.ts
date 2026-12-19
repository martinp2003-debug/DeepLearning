import type { Visual, WorkedExample } from './types'
import { attentionPattern } from './synth'
import { crossAttention, embeddingVisual, positionalStrip } from './transformers.synth'

// ---- Transformer demo: "the black cat sleeps" → "le chat noir dort" ----
// Approximated: word vectors are seeded random, attention is hand-shaped (locality + a few
// semantic links), positional encoding is the real sinusoidal formula.

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

const SRC = ['the', 'black', 'cat', 'sleeps', '</s>']
const TARGET = ['le', 'chat', 'noir', 'dort', '</s>']
// What the decoder receives: the target shifted right, starting with "<s>".
const SHIFTED = ['<s>', 'le', 'chat', 'noir', 'dort']
// Row i answers the prefix SHIFTED[0..i]: it predicts TARGET[i].
const PREDICTED = [
  { token: 'le', p: 0.92 },
  { token: 'chat', p: 0.88 },
  { token: 'noir', p: 0.71 },
  { token: 'dort', p: 0.9 },
  { token: '</s>', p: 0.95 },
]

const generation = (current?: number): Visual => ({
  kind: 'flow', diagram: 'generation', source: SRC, shifted: SHIFTED, predicted: PREDICTED, current,
  caption: current === undefined ? 'source · target shifted right · predicted next words' : 'after "<s> le chat", the next word is "noir"',
})

const encoderAttention = lazy(() => attentionPattern(5, { links: [[1, 2], [2, 3], [3, 2]], seed: 4 }))
const maskedAttention = lazy(() => attentionPattern(5, { causal: true, links: [[2, 1], [3, 2], [4, 3]], seed: 5 }))
// The row of "chat" writes "noir", so it looks at "black", although "black" comes before "cat".
const cross = lazy(() => crossAttention(5, 5, { 0: [[0, 3]], 1: [[2, 3]], 2: [[1, 3.5]], 3: [[3, 3]], 4: [[4, 3]] }, 3))
const positions = lazy(() => ({
  kind: 'vectors' as const,
  rows: SRC.map((_, i) => ({ label: `pos ${i}`, values: positionalStrip(i, 256) })),
  caption: 'the position signal added to each word vector (128 sines and 128 cosines, fast to slow)',
}))

const noirProbs = (): Visual => ({
  kind: 'probs',
  items: [{ label: 'noir', p: 0.71 }, { label: 'blanc', p: 0.09 }, { label: 'petit', p: 0.07 }, { label: 'dort', p: 0.05 }, { label: 'est', p: 0.04 }, { label: '</s>', p: 0.01 }],
  target: 'noir',
  caption: 'next word after "<s> le chat"',
})

export const examples: WorkedExample[] = [
  {
    presetId: 'transformer-full',
    title: 'Translate "the black cat sleeps" into French',
    input: {
      kind: 'sequence',
      description: 'A batch of 16 sentences of 64 source tokens. Follow one: "the black cat sleeps" (4 words + an end token). The decoder side receives the French words written so far.',
      visual: () => ({ kind: 'tokens', tokens: SRC, caption: 'source tokens (English)' }),
    },
    steps: [
      { layerId: 'src_embedding', op: 'table lookup, 256 numbers', text: 'Each English token becomes a vector of 256 numbers. Nothing tells the model the order yet: shuffle the words and the vectors stay the same.', visual: () => embeddingVisual(SRC, 256, '5 of 64 tokens × 256 values') },
      { layerId: 'pos_encoding', op: '+ sine and cosine waves', text: 'Sine and cosine waves of 128 different frequencies give each position its own barcode, added to the word vectors. Now "black cat" ≠ "cat black".', visual: () => positions() },
      {
        layerId: 'transformer', part: 'encoder self-attention', anchor: 'encoder', shape: [16, 64, 256], op: 'self-attention, 8 heads',
        text: 'The encoder reads the whole source at once: each English word looks at every other one, none hidden. Here "black" looks at "cat" to know what it describes. 3 such layers.',
        visual: () => ({ kind: 'attention', rows: SRC, cols: SRC, weights: encoderAttention(), caption: 'encoder self-attention, one head' }),
      },
      {
        layerId: 'transformer', part: 'target shifted right', anchor: 'shifted-target', op: 'shift right, add "<s>"',
        text: 'In training, shift the correct French sentence right and put "<s>" first. The decoder sees only the earlier tokens when it predicts the next token ID.',
        before: () => ({ kind: 'tokens', tokens: TARGET, caption: 'the French sentence (target)' }),
        visual: () => generation(),
      },
      {
        layerId: 'transformer', part: 'masked self-attention', anchor: 'decoder', op: 'masked self-attention',
        text: 'Each French position may look only at itself and the words before it: the future is hidden (the empty cells). Without the mask, "chat" could read "noir" and just copy it.',
        before: () => ({ kind: 'tokens', tokens: SHIFTED, caption: 'decoder input' }),
        visual: () => ({ kind: 'attention', rows: SHIFTED, cols: SHIFTED, weights: maskedAttention(), caption: 'decoder self-attention: no looking right' }),
      },
      {
        layerId: 'transformer', part: 'cross-attention', anchor: 'memory', op: 'cross-attention',
        text: 'The French positions now look at the English words. The row "chat", which will write "noir", looks at "black" although "black" comes before "cat": the order differs between languages.',
        visual: () => ({ kind: 'attention', rows: SHIFTED, cols: SRC, weights: cross(), caption: 'cross-attention: French rows look at English columns' }),
      },
      {
        layerId: 'generator', op: 'Linear 256 → 10 000',
        text: 'A Linear layer (256 → 10 000) scores the French vocabulary at each position. After "<s> le chat", "noir" is the best next word, at 71 %.',
        before: () => embeddingVisual(SHIFTED, 256, 'decoder output: 256 numbers per position'),
        visual: () => generation(2),
      },
    ],
    training: {
      text: 'This example shows 5 of the model’s 48 positions. Cross-entropy compares vocabulary logits with one correct token ID per position. For "noir": −ln 0.71 ≈ 0.34. The five-position mean is 0.14.',
      op: 'cross-entropy per word',
      visual: noirProbs,
      backprop: 'The error flows back from the 10 000-way output through the 3 decoder layers. Cross-attention hands it to the 3 encoder layers and the source embedding. The sine positions have no weights.',
    },
    output: 'For each of the 48 target positions, 10 000 token scores (logits), turned into probabilities by softmax at inference. Generation picks "noir", appends it, and repeats until "</s>": "le chat noir dort".',
  },
]
