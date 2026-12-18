import type { Architecture } from '@/engine'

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
