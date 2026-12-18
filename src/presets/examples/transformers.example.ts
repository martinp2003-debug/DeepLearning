import type { Visual, WorkedExample } from './types'
import { addVectors, crossAttention, embeddingVisual, positionalRow, positionalStrip, probsVisual, selfAttention, wordVector } from './transformers.synth'

// ---- Transformer demos: a sentence travels through the four Transformer presets ----
// Approximated: word vectors are seeded random, attention is hand-shaped (locality + a few
// semantic links), positional encoding is the real sinusoidal formula.

function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

function attentionVisual(rows: string[], cols: string[], weights: ReturnType<typeof selfAttention>, caption: string): Visual {
  return { kind: 'attention', rows, cols, weights, caption }
}

// 1. Encoder: movie review sentiment. "not bad" is positive: attention must link "not" and "bad".
const REVIEW = ['[CLS]', 'the', 'movie', 'was', 'not', 'bad', 'at', 'all', '[SEP]']
const reviewAttention = lazy(() =>
  selfAttention(REVIEW.length, { seed: 11, sink: 8, links: [[5, 4, 3.2], [4, 5, 2.6], [7, 5, 1.6], [7, 4, 1.6], [0, 5, 1.6], [0, 4, 1.4], [3, 2, 1.4], [2, 1, 1.2]] }),
)

// 2. Decoder: next-word prediction. The causal mask hides the future.
const PROMPT = ['The', 'cat', 'sat', 'on', 'the']
const promptAttention = lazy(() => selfAttention(PROMPT.length, { seed: 5, causal: true, links: [[2, 1, 2], [3, 2, 1.2], [4, 3, 1], [4, 1, 1.2]] }))

// 3. Encoder–decoder: English → French, with the adjective moving after the noun.
const SRC = ['the', 'black', 'cat', 'sleeps', '</s>']
const TGT = ['<s>', 'le', 'chat', 'noir', 'dort']
const translation = lazy(() => crossAttention(TGT.length, SRC.length, { 0: [[0, 1]], 1: [[0, 3]], 2: [[2, 3.2]], 3: [[1, 3.2]], 4: [[3, 3.2]] }, 3))
const positions = lazy(() => ({
  kind: 'vectors' as const,
  rows: SRC.map((_, i) => ({ label: `pos ${i}`, values: positionalStrip(i, 256) })),
  caption: 'the position signal added to each word vector (128 sines and 128 cosines, grouped here for readability, fast to slow)',
}))

// 4. Vaswani base: the famous "it" → "animal" example, English → German.
const STORY = ['The', 'animal', "didn't", 'cross', 'the', 'street', 'because', 'it', 'was', 'too', 'tired', '</s>']
const storyAttention = lazy(() =>
  selfAttention(STORY.length, { seed: 9, sink: 11, locality: 0.5, links: [[7, 1, 3.6], [7, 5, 1.6], [7, 10, 0.8], [10, 7, 1], [10, 1, 1], [3, 1, 1.4], [5, 3, 1.2]] }),
)

export const examples: WorkedExample[] = [
  {
    presetId: 'transformer-encoder',
    title: 'Is this movie review positive?',
    input: {
      kind: 'text',
      description: 'A batch of 16 reviews of 64 token ids each (short ones are padded). Follow one: "The movie was not bad at all", cut into 9 tokens, the rest is padding.',
      visual: () => ({ kind: 'tokens', tokens: REVIEW, caption: '9 of the 64 positions, then padding' }),
    },
    steps: [
      { layerId: 'embedding', text: 'Each token id picks one row of a 10 000 × 256 table: every word becomes a vector of 256 numbers. "bad" and "not" are still just two unrelated words here.', visual: () => embeddingVisual(REVIEW, 256, '9 of 64 tokens × 256 values') },
      { layerId: 'encoder', text: 'In 2 layers of 8 heads, every token looks at all the others and takes in what matters. Here "bad" looks at "not", so its vector can now mean "not bad". This small model has no positional encoding, so it cannot see word order; a real one such as BERT adds it.', visual: () => attentionVisual(REVIEW, REVIEW, reviewAttention(), 'one head: who looks at whom (rows look at columns) · 8 heads × 2 layers in all') },
      { layerId: 'fc', text: 'A Linear layer turns each token vector (256) into 2 scores. We read the one of [CLS], the token that summarises the sentence: positive wins, because "not bad" ≠ "bad".', visual: () => probsVisual([['positive', 2.6], ['negative', -0.1]], 'softmax of the 2 scores of [CLS]') },
    ],
    output: 'For each of the 16 reviews, 2 scores (positive / negative) at every position; the one at [CLS] is the verdict. This review is positive.',
  },
  {
    presetId: 'transformer-decoder',
    title: 'Finish the sentence: "The cat sat on the…"',
    input: {
      kind: 'text',
      description: 'A batch of 16 prompts of 64 token ids. Follow one: "The cat sat on the", 5 tokens (the rest is padding). The model must guess the next word.',
      visual: () => ({ kind: 'tokens', tokens: PROMPT, caption: '5 of the 64 positions' }),
    },
    steps: [
      { layerId: 'embedding', text: 'The 5 token ids become 5 vectors of 256 numbers, looked up in a 10 000 × 256 table. The same id always gives the same vector, wherever it appears. "The" and "the" may have different ids, and so different vectors.', visual: () => embeddingVisual(PROMPT, 256, '5 of 64 tokens × 256 values') },
      { layerId: 'decoder', text: 'Two decoder layers of 8 heads, with a causal mask: a token may only look at itself and the past (the empty upper triangle). The last "the" gathers "cat sat on" to prepare its guess.', visual: () => attentionVisual(PROMPT, PROMPT, promptAttention(), 'one head, causal mask: no looking ahead · 8 heads × 2 layers in all') },
      { layerId: 'lm_head', text: 'A Linear layer (256 → 10 000) gives every vocabulary word a score at every position. At the last position, "mat" wins, the way "sat on the" usually ends.', visual: () => probsVisual([['mat', 4.2], ['floor', 3.4], ['sofa', 3.0], ['roof', 2.3], ['bed', 2.1], ['table', 1.9], ['moon', -0.5]], 'next-word probabilities at the last position (top of 10 000)') },
    ],
    output: 'For each position, 10 000 next-token scores (logits), turned into probabilities by softmax at inference. We sample or take "mat", append it to the prompt, and run again to write the next word.',
  },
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
  {
    presetId: 'transformer-base-vaswani',
    title: 'Who is "it"? The animal or the street?',
    input: {
      kind: 'sequence',
      description: 'A batch of 16 English sentences of 64 tokens. Follow one: "The animal didn\'t cross the street because it was too tired" (11 words + an end token), to be translated into German.',
      visual: () => ({ kind: 'tokens', tokens: STORY, caption: '12 of the 64 positions (the real model uses sub-word pieces)' }),
    },
    steps: [
      { layerId: 'src_embedding', text: 'Each token picks a row of a 37 000 × 512 table, 512 numbers per word. That table alone holds 18.9 M parameters.', visual: () => embeddingVisual(STORY, 512, '12 of 64 tokens × 512 values') },
      { layerId: 'pos_encoding', text: 'The sinusoidal position signal is added: the same word at another place gets another vector, and no parameter is learned for it.', visual: () => ({ kind: 'vectors', rows: STORY.slice(0, 8).map((t, i) => ({ label: t, values: addVectors(wordVector(t, 512), positionalRow(i, 512)) })), caption: 'word + position, 8 of 12 tokens shown × 512 values' }) },
      { layerId: 'transformer', text: '6 encoder layers, then 6 decoder layers, 8 heads each. In the encoder, "it" attends mostly to "animal", not to "street": the model resolved the pronoun, which German needs ("es", not "sie").', visual: () => attentionVisual(STORY, STORY, storyAttention(), 'encoder self-attention, one head: "it" looks at "animal" · 8 heads × 6 layers') },
      { layerId: 'generator', text: 'A Linear layer (512 → 37 000) scores the German vocabulary. After "…nicht, weil es zu", the model is confident about the next word.', visual: () => probsVisual([['müde', 7], ['erschöpft', 4.4], ['spät', 3.2], ['schwer', 2.4], ['groß', 2.0], ['laut', 1.5]], 'next German word, among 37 000') },
    ],
    output: 'For each of the 64 target positions, 37 000 token scores (logits), turned into probabilities by softmax at inference. Decoding repeats until the end token: "Das Tier überquerte die Straße nicht, weil es zu müde war."',
  },
]
