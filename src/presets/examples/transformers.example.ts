import type { Visual, WorkedExample } from './types'
import { crossAttention, embeddingVisual, positionalStrip, probsVisual } from './transformers.synth'

// ---- Transformer demo: a sentence travels through an encoder and decoder ----
// Approximated: word vectors are seeded random, attention is hand-shaped (locality + a few
// semantic links), positional encoding is the real sinusoidal formula.

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

function attentionVisual(rows: string[], cols: string[], weights: ReturnType<typeof crossAttention>, caption: string): Visual {
  return { kind: 'attention', rows, cols, weights, caption }
}

// Encoder–decoder: English → French, with the adjective moving after the noun.
const SRC = ['the', 'black', 'cat', 'sleeps', '</s>']
const TGT = ['<s>', 'le', 'chat', 'noir', 'dort']
const translation = lazy(() => crossAttention(TGT.length, SRC.length, { 0: [[0, 1]], 1: [[0, 3]], 2: [[2, 3.2]], 3: [[1, 3.2]], 4: [[3, 3.2]] }, 3))
const positions = lazy(() => ({
  kind: 'vectors' as const,
  rows: SRC.map((_, i) => ({ label: `pos ${i}`, values: positionalStrip(i, 256) })),
  caption: 'the position signal added to each word vector (128 sines and 128 cosines, grouped here for readability, fast to slow)',
}))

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
      { layerId: 'src_embedding', text: 'Each English token becomes a vector of 256 numbers. Nothing tells the model the order yet: shuffle the words and the vectors stay the same.', visual: () => embeddingVisual(SRC, 256, '5 of 64 tokens × 256 values') },
      { layerId: 'pos_encoding', text: 'Sine and cosine waves of 128 different frequencies give each position its own barcode, added to the word vectors. Now "black cat" ≠ "cat black".', visual: () => positions() },
      { layerId: 'transformer', text: '3 encoder layers let the English words read each other; 3 decoder layers write French (48 positions) while looking back at them. "noir" attends to "black" although it comes after "chat".', visual: () => attentionVisual(TGT, SRC, translation(), 'cross-attention, one head: French words (rows) look at English words (columns)') },
      { layerId: 'generator', text: 'A Linear layer (256 → 10 000) scores the French vocabulary at each position. After "<s> le chat", "noir" is the best next word.', visual: () => probsVisual([['noir', 6], ['dort', 3.2], ['est', 2.6], ['blanc', 2.0], ['petit', 1.6], ['</s>', 0.4]], 'next French word after "le chat"') },
    ],
    output: 'For each of the 48 target positions, 10 000 token scores (logits), turned into probabilities by softmax at inference. Generation picks "noir", appends it, and repeats until "</s>": "le chat noir dort".',
  },
]
