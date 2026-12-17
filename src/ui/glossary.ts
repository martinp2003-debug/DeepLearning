/** One-sentence help for every hyperparameter, shown when hovering a label. Keyed by param, or "Type.param". */
import type { ParamDef } from '@/engine'

const GLOSSARY: Record<string, string> = {
  out_channels: 'Number of filters, so also the number of channels of the output (C_out).',
  kernel_size: 'Side of the sliding window, k. One number for a square window, or one per dimension: 3,5.',
  stride: 'Step of the window, s. A stride of 2 divides the size by about 2.',
  padding: 'Zeros added on each side of the input, p. With stride 1 and an odd kernel, p = (k − 1) / 2 keeps the size.',
  dilation: 'Gap between kernel elements, d. The kernel then covers d·(k − 1) + 1 positions with the same number of weights.',
  groups: 'Splits the channels into g independent convolutions, dividing the weights by g. Must divide both C_in and C_out; g = C_in is a depthwise convolution.',
  output_padding: 'Extra size added on one side of the output, when several output sizes are possible. Must be smaller than stride or dilation.',
  bias: 'Adds one learned constant per output unit or filter.',
  ceil_mode: 'Rounds the output size up instead of down, which keeps a last, incomplete window.',
  count_include_pad: 'Counts the padding zeros in the average. Changes values only, never the shape.',
  output_size: 'Spatial size of the output, whatever the input size: 1 for global pooling, or one value per dimension.',
  out_features: 'Number of neurons, so the size of the last dimension of the output.',
  start_dim: 'First dimension to merge. 1 keeps the batch dimension (0) apart.',
  end_dim: 'Last dimension to merge. −1 means the last one.',
  shape: 'Target shape without the batch, such as 64,7,7. A single −1 is computed for you.',
  p: 'Probability of zeroing each value during training. No effect on shapes or parameters.',
  negative_slope: 'Slope for negative inputs. No effect on shapes or parameters.',
  dim: 'Dimension that sums to 1, batch included. −1 means the last one.',
  eps: 'Small constant that avoids dividing by zero. No effect on shapes or parameters.',
  momentum: 'Update speed of the running mean and variance. No effect on shapes or parameters.',
  affine: 'Learns a scale γ and a shift β per channel: 2·C parameters.',
  track_running_stats: 'Stores a running mean and variance per channel: 2·C values that are not trained.',
  normalized_dims: 'How many trailing dimensions are normalized together. 1 means the features only.',
  elementwise_affine: 'Learns a scale γ and a shift β for each normalized element.',
  hidden_size: 'Size H of the hidden state h.',
  num_layers: 'Number of stacked layers. Each one reads the output of the one before.',
  bidirectional: 'Adds a second set of weights that reads the sequence backwards. The output doubles to 2·H.',
  return_sequences: 'On: one output per time step, (N, L, …). Off: the last step only, (N, …).',
  nonlinearity: 'Activation of the cell. No effect on shapes or parameters.',
  proj_size: 'Projects the hidden state down to this size (PyTorch only). 0 means no projection.',
  reset_after: 'Keras only. On: two bias vectors per cell, like PyTorch. Off: one.',
  num_embeddings: 'Vocabulary size V: number of rows of the table.',
  embedding_dim: 'Length E of the vector stored for each token.',
  num_heads: 'Number of attention heads h. Each works on d_k = E / h features, so h must divide E.',
  nhead: 'Number of attention heads h. Each works on d_k = E / h features, so h must divide E.',
  dim_feedforward: 'Hidden size F of the two-layer MLP applied to each position (E → F → E).',
  dropout: 'Dropout probability. No effect on shapes or parameters.',
  activation: 'Activation of the feed-forward block. No effect on shapes or parameters.',
  norm_first: 'Normalizes before each block instead of after. Same shapes and parameters.',
  'LayerNorm.bias': 'Learns the shift β as well as the scale γ.',
  'MaxPool.padding': 'Padding added on each side, p. At most half the kernel.',
}

export function helpFor(type: string, def: ParamDef): string | undefined {
  const key = /Pool\dd$/.test(type) && def.key === 'padding' ? 'MaxPool.padding' : `${type}.${def.key}`
  return GLOSSARY[key] ?? GLOSSARY[def.key] ?? def.help
}
