import type { Architecture } from '@/engine'

/** Two stacked LSTM layers; only the last time step feeds the classifier. */
export const lstmStacked: Architecture = {
  version: 1,
  name: 'Stacked LSTM',
  framework: 'pytorch',
  input: [32, 50, 16],
  layers: [
    { id: 'lstm', type: 'LSTM', params: { hidden_size: 128, num_layers: 2, bidirectional: false, return_sequences: false } },
    { id: 'fc', type: 'Linear', params: { out_features: 10 } },
  ],
}

/** Text classifier: Embedding → bidirectional LSTM → Linear. Input = token ids (N, L). */
export const bilstm: Architecture = {
  version: 1,
  name: 'Bidirectional LSTM',
  framework: 'pytorch',
  input: [32, 100],
  layers: [
    { id: 'embedding', type: 'Embedding', params: { num_embeddings: 10000, embedding_dim: 128 } },
    { id: 'bilstm', type: 'LSTM', params: { hidden_size: 64, num_layers: 1, bidirectional: true, return_sequences: false } },
    { id: 'fc', type: 'Linear', params: { out_features: 2 } },
  ],
}

/** Encoder-only Transformer (BERT-like, small): Embedding → 2 encoder layers → Linear. */
export const transformerEncoder: Architecture = {
  version: 1,
  name: 'Transformer encoder',
  framework: 'pytorch',
  input: [16, 64],
  layers: [
    { id: 'embedding', type: 'Embedding', params: { num_embeddings: 10000, embedding_dim: 256 } },
    { id: 'encoder', type: 'TransformerEncoder', params: { num_layers: 2, nhead: 8, dim_feedforward: 1024, dropout: 0.1 } },
    { id: 'fc', type: 'Linear', params: { out_features: 2 } },
  ],
}

/** Decoder-only Transformer (GPT-like, small): Embedding → decoder layers → vocabulary logits. */
export const transformerDecoder: Architecture = {
  version: 1,
  name: 'Transformer decoder',
  framework: 'pytorch',
  input: [16, 64],
  layers: [
    { id: 'embedding', type: 'Embedding', params: { num_embeddings: 10000, embedding_dim: 256 } },
    { id: 'decoder', type: 'TransformerDecoder', params: { num_layers: 2, nhead: 8, dim_feedforward: 1024, dropout: 0.1, cross_attention: false } },
    { id: 'lm_head', type: 'Linear', params: { out_features: 10000 } },
  ],
}

/**
 * Encoder–decoder Transformer (small). The chain holds the source side; the target embedding
 * is not part of nn.Transformer and is not counted.
 */
export const transformerFull: Architecture = {
  version: 1,
  name: 'Transformer (encoder–decoder)',
  framework: 'pytorch',
  input: [16, 64],
  layers: [
    { id: 'src_embedding', type: 'Embedding', params: { num_embeddings: 10000, embedding_dim: 256 } },
    { id: 'pos_encoding', type: 'PositionalEncoding', params: { max_len: 5000, learned: false } },
    { id: 'transformer', type: 'Transformer', params: { nhead: 8, num_encoder_layers: 3, num_decoder_layers: 3, dim_feedforward: 1024, dropout: 0.1, tgt_len: 48 } },
    { id: 'generator', type: 'Linear', params: { out_features: 10000 } },
  ],
}

/**
 * Base model of "Attention Is All You Need" (Vaswani et al., 2017), without weight sharing.
 * Shared, the three V×E matrices are one: 44 140 544 + 37 000·512 = 63 084 544 (the paper rounds to 65M).
 */
export const transformerBase: Architecture = {
  version: 1,
  name: 'Transformer base (Vaswani et al., 2017)',
  framework: 'pytorch',
  input: [16, 64],
  layers: [
    { id: 'src_embedding', type: 'Embedding', params: { num_embeddings: 37000, embedding_dim: 512 } },
    { id: 'pos_encoding', type: 'PositionalEncoding', params: { max_len: 5000, learned: false } },
    { id: 'transformer', type: 'Transformer', params: { nhead: 8, num_encoder_layers: 6, num_decoder_layers: 6, dim_feedforward: 2048, dropout: 0.1, tgt_len: 64 } },
    { id: 'generator', type: 'Linear', params: { out_features: 37000 } },
  ],
}
