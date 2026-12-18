import type { Architecture } from '@/engine'
import { generativePresets } from './generative'
import { visionPresets } from './vision'

/** Sections of the Presets menu, in display order. */
export const PRESET_GROUPS = [
  'Classification',
  'Sequences',
  'Transformers',
  'Classification · CNNs',
  'Detection',
  'Segmentation',
  'Generative · auto-encoders',
  'Generative · GANs',
  'Generative · diffusion',
] as const
export type PresetGroup = (typeof PRESET_GROUPS)[number]

export interface Preset {
  id: string
  name: string
  group: PresetGroup
  description: string
  /** KaTeX: the one formula that explains how the model is trained. */
  objective?: string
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

export const presets: Preset[] = [
  { id: 'reference-cnn', name: 'Reference CNN', group: 'Classification', description: 'A small image classifier, and a good place to start. Three convolutions detect larger and larger patterns, pooling shrinks the maps, and two linear layers choose between 10 classes. It has 1 676 602 parameters, 96 % of them in the first linear layer.', architecture: referenceCnn },
  { id: 'cnn-classifier', name: 'CNN classifier', group: 'Classification', description: 'A compact classifier for tiny 32×32 colour photos (CIFAR-10). Each convolution is followed by batch normalization and ReLU. Averaging each channel at the end replaces the usual large linear layer, so it needs only 94 986 parameters.', architecture: cnnClassifier },
  { id: 'lenet5', name: 'LeNet-5', group: 'Classification', description: 'One of the first convolutional networks (1998), made to read handwritten digits. Two convolutions find strokes and curves, then three linear layers decide. It uses tanh and average pooling, the habits of its time, and has 61 706 parameters.', architecture: lenet5 },
  { id: 'mlp', name: 'MLP', group: 'Classification', description: 'A network with only linear layers, for 28×28 digits unrolled into 784 numbers. Every neuron reads all the pixels, so it ignores which ones are neighbours. Compare its 235 146 parameters with the 61 706 of LeNet-5.', architecture: mlp },
  { id: 'lstm-stacked', name: 'Stacked LSTM', group: 'Sequences', description: 'Classifies a sequence of measurements, such as 50 readings from a motion sensor. Two LSTM layers read it step by step, and the last state summarizes the whole recording. A linear layer turns it into 10 scores.', architecture: lstmStacked },
  { id: 'bilstm', name: 'Bidirectional LSTM', group: 'Sequences', description: 'Decides whether a text is positive or negative. One LSTM reads it from left to right and another from right to left, so each word is understood with what comes before and after. Most of the parameters are in the table of word vectors.', architecture: bilstm },
  { id: 'transformer-encoder', name: 'Transformer encoder', group: 'Transformers', description: 'Reads a whole text at once: in two layers, every word looks at all the others to adjust its meaning. A linear layer then gives 2 scores per position. This is the family of BERT.', architecture: transformerEncoder },
  { id: 'transformer-decoder', name: 'Transformer decoder', group: 'Transformers', description: 'Predicts the next word, as GPT does. Each position can only look at the words before it, and the last layer gives one score to each of the 10 000 words of the vocabulary.', architecture: transformerDecoder },
  { id: 'transformer-full', name: 'Transformer (encoder–decoder)', group: 'Transformers', description: 'Translates a sentence: 3 encoder layers read the source, then 3 decoder layers write the target while consulting it. The positional encoding gives the model the word order. The table of target word vectors is a separate input and is not counted.', architecture: transformerFull },
  {
    id: 'transformer-base-vaswani',
    name: 'Transformer base (Vaswani et al., 2017)', group: 'Transformers',
    description: 'The translation model of the paper "Attention Is All You Need": 6 encoder and 6 decoder layers, with vectors of size 512. It has 82 065 544 parameters here. The paper reuses one matrix for the word vectors and the output layer, which would bring this down to 63 084 544.',
    architecture: transformerBase,
  },
  ...visionPresets,
  ...generativePresets,
]
