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
  name: 'CNN de référence',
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

// TODO(io-presets worker): add the other presets listed in docs/layer-catalog.md
export const presets: Preset[] = [
  { id: 'reference-cnn', name: 'CNN de référence', description: '16×3×128×128 → 10 classes', architecture: referenceCnn },
]
