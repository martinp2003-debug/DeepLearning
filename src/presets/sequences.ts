import type { Architecture } from '@/engine'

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
