import type { Architecture } from '@/engine'

export interface Preset {
  id: string
  name: string
  description: string
  architecture: Architecture
}

/** Reference CNN from the spec: 1 676 602 params, output (16, 10). */
export const referenceCnn: Architecture = {
  version: 1,
  name: 'Reference CNN',
  framework: 'pytorch',
  input: [16, 3, 128, 128],
  layers: [
    { id: 'c1', type: 'Conv2d', params: { out_channels: 64, kernel_size: 7, stride: 1, padding: 3 } },
    { id: 'p1', type: 'MaxPool2d', params: { kernel_size: 2, stride: 2 } },
    { id: 'c2', type: 'Conv2d', params: { out_channels: 32, kernel_size: 5, stride: 1, padding: 0 } },
    { id: 'p2', type: 'MaxPool2d', params: { kernel_size: 2, stride: 2 } },
    { id: 'c3', type: 'Conv2d', params: { out_channels: 16, kernel_size: 3, stride: 1, padding: 0 } },
    { id: 'p3', type: 'MaxPool2d', params: { kernel_size: 2, stride: 2 } },
    { id: 'f', type: 'Flatten', params: {} },
    { id: 'l1', type: 'Linear', params: { out_features: 512 } },
    { id: 'l2', type: 'Linear', params: { out_features: 10 } },
  ],
}

const conv = (id: string, out: number, k: number, pad = 0): Architecture['layers'][number] => ({
  id,
  type: 'Conv2d',
  params: { out_channels: out, kernel_size: k, stride: 1, padding: pad },
})
const bn = (id: string) => ({ id, type: 'BatchNorm2d', params: {} })
const relu = (id: string) => ({ id, type: 'ReLU', params: {} })
const maxpool = (id: string) => ({ id, type: 'MaxPool2d', params: { kernel_size: 2, stride: 2 } })

/** 3×32×32 (CIFAR-10): three conv-BN-ReLU blocks, global average pooling, linear head. */
export const cnnClassifier: Architecture = {
  version: 1,
  name: 'CNN classifier (CIFAR-10)',
  framework: 'pytorch',
  input: [32, 3, 32, 32],
  layers: [
    conv('conv1', 32, 3, 1), bn('bn1'), relu('relu1'), maxpool('pool1'),
    conv('conv2', 64, 3, 1), bn('bn2'), relu('relu2'), maxpool('pool2'),
    conv('conv3', 128, 3, 1), bn('bn3'), relu('relu3'),
    { id: 'gap', type: 'AdaptiveAvgPool2d', params: { output_size: 1 } },
    { id: 'flatten', type: 'Flatten', params: {} },
    { id: 'fc', type: 'Linear', params: { out_features: 10 } },
  ],
}

/** LeNet-5, classic variant (tanh + average pooling): 61 706 parameters. */
export const lenet5: Architecture = {
  version: 1,
  name: 'LeNet-5',
  framework: 'pytorch',
  input: [16, 1, 32, 32],
  layers: [
    conv('c1', 6, 5),
    { id: 't1', type: 'Tanh', params: {} },
    { id: 's2', type: 'AvgPool2d', params: { kernel_size: 2, stride: 2 } },
    conv('c3', 16, 5),
    { id: 't3', type: 'Tanh', params: {} },
    { id: 's4', type: 'AvgPool2d', params: { kernel_size: 2, stride: 2 } },
    { id: 'flatten', type: 'Flatten', params: {} },
    { id: 'f5', type: 'Linear', params: { out_features: 120 } },
    { id: 't5', type: 'Tanh', params: {} },
    { id: 'f6', type: 'Linear', params: { out_features: 84 } },
    { id: 't6', type: 'Tanh', params: {} },
    { id: 'out', type: 'Linear', params: { out_features: 10 } },
  ],
}

/** Fully connected network on flattened 28×28 images (MNIST). */
export const mlp: Architecture = {
  version: 1,
  name: 'MLP (MNIST)',
  framework: 'pytorch',
  input: [64, 784],
  layers: [
    { id: 'fc1', type: 'Linear', params: { out_features: 256 } },
    relu('relu1'),
    { id: 'drop1', type: 'Dropout', params: { p: 0.5 } },
    { id: 'fc2', type: 'Linear', params: { out_features: 128 } },
    relu('relu2'),
    { id: 'drop2', type: 'Dropout', params: { p: 0.5 } },
    { id: 'fc3', type: 'Linear', params: { out_features: 10 } },
  ],
}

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
    { id: 'decoder', type: 'TransformerDecoder', params: { num_layers: 2, nhead: 8, dim_feedforward: 1024, dropout: 0.1 } },
    { id: 'lm_head', type: 'Linear', params: { out_features: 10000 } },
  ],
}

export const presets: Preset[] = [
  { id: 'reference-cnn', name: 'Reference CNN', description: '16×3×128×128 → 10 classes, 1 676 602 parameters.', architecture: referenceCnn },
  { id: 'cnn-classifier', name: 'CNN classifier', description: 'CIFAR-10 (3×32×32): conv-BN-ReLU blocks, global average pooling, linear head.', architecture: cnnClassifier },
  { id: 'lenet5', name: 'LeNet-5', description: 'Classic 1×32×32 digit recognizer (tanh, average pooling): 61 706 parameters.', architecture: lenet5 },
  { id: 'mlp', name: 'MLP', description: '784 → 256 → 128 → 10 with ReLU and Dropout.', architecture: mlp },
  { id: 'lstm-stacked', name: 'Stacked LSTM', description: '2-layer LSTM returning the last step, then a linear classifier.', architecture: lstmStacked },
  { id: 'bilstm', name: 'Bidirectional LSTM', description: 'Embedding → bidirectional LSTM → Linear (text classification).', architecture: bilstm },
  { id: 'transformer-encoder', name: 'Transformer encoder', description: 'Embedding → 2 encoder layers (8 heads) → Linear.', architecture: transformerEncoder },
  { id: 'transformer-decoder', name: 'Transformer decoder', description: 'Embedding → 2 decoder layers → vocabulary projection.', architecture: transformerDecoder },
]
