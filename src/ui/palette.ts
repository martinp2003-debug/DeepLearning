/**
 * The colour code of the whole app: one colour = one role, in the network view, the table, the layer
 * list, the gallery, the Inside diagrams and the extension. Pure: no React, no DOM.
 *
 * Three roles are not operations. `open` says "this box is a shortcut for a diagram: open it", so a
 * Bottleneck never looks like a plain convolution. `key` marks the block that makes a model special. `loss` is
 * the training objective, drawn after the output.
 */
import type { InternalKind, InternalNode } from '@/engine'
import type { Tone } from '@/presets/examples'

export type Role = 'key' | 'open' | 'loss' | 'conv' | 'linear' | 'pooling' | 'activation' | 'norm' | 'fixed' | 'state' | 'tensor'

export interface RoleStyle {
  color: string
  name: string
}

/** In the order of the colour key. */
export const ROLES: Record<Role, RoleStyle> = {
  key: { color: '#ffa94d', name: 'What makes this model special' },
  open: { color: '#d0bfff', name: 'Group of steps: open it to see inside' },
  loss: { color: '#f783ac', name: 'Loss: what training minimizes' },
  conv: { color: '#a5d8ff', name: 'Convolution' },
  linear: { color: '#ffec99', name: 'Linear layer or learned table' },
  pooling: { color: '#b2f2bb', name: 'Pooling or resizing' },
  activation: { color: '#ffc9c9', name: 'Activation, gate or softmax' },
  norm: { color: '#99e9f2', name: 'Normalization' },
  fixed: { color: '#e3d5bd', name: 'Fixed operation: sum, product, reshape, dropout…' },
  state: { color: '#d8f5a2', name: 'Memory carried between time steps' },
  tensor: { color: '#e9ecef', name: 'Input or output tensor' },
}

/** Annotations of the worked demos (boxes, masks, branches): saturated enough to read on a photo in both themes. */
export const MARKS: Record<Tone, string> = {
  violet: '#7367f0',
  orange: '#e8710a',
  blue: '#1c7ed6',
  green: '#2b9a44',
  pink: '#e0559a',
  grey: '#868e96',
}

/** Layer types with an Inside diagram. A unit test compares this list with what the engine returns. */
const OPENABLE = new Set([
  'RNN', 'LSTM', 'GRU',
  'Embedding', 'MultiheadAttention', 'FeedForward', 'TransformerEncoder', 'TransformerDecoder', 'Transformer',
  'BasicBlock', 'Bottleneck', 'InvertedResidual', 'Inception', 'FPN', 'RPN', 'RoIHeads', 'RetinaNetHead', 'YOLOv1Head', 'UNetClassic',
  'VAEBottleneck', 'VectorQuantizer', 'ModulatedConv2d', 'StyleBlock',
  'PatchEmbed', 'DiTConditioning', 'DiTBlock', 'DiTFinalLayer', 'UNet2D', 'ControlNet',
])
export const isOpenable = (type: string): boolean => OPENABLE.has(type)

export const NO_KEY_BLOCKS: readonly string[] = []

/** Role of a layer type. `keyBlocks`: the types that make the loaded model special. */
export function roleOf(type: string, keyBlocks: readonly string[] = NO_KEY_BLOCKS): Role {
  if (keyBlocks.includes(type)) return 'key'
  if (OPENABLE.has(type)) return 'open'
  if (/^Conv/.test(type)) return 'conv'
  if (type === 'Linear') return 'linear'
  if (/Pool\dd$|^Upsample$/.test(type)) return 'pooling'
  if (/Norm/.test(type)) return 'norm'
  if (/^(\w*ReLU6?|ELU|GELU|SiLU|Mish|Sigmoid|Tanh|Softmax|LogSoftmax|Softplus|Hard\w+)$/.test(type)) return 'activation'
  return 'fixed'
}

export const styleOf = (type: string, keyBlocks?: readonly string[]): RoleStyle => ROLES[roleOf(type, keyBlocks)]

const KIND_ROLE: Record<InternalKind, Role> = {
  input: 'tensor', output: 'tensor', state: 'state',
  linear: 'linear', lookup: 'linear',
  gate: 'activation', activation: 'activation', softmax: 'activation',
  elementwise: 'fixed', residual: 'fixed', matmul: 'fixed', split: 'fixed', concat: 'fixed',
  norm: 'norm', block: 'open',
}
export const roleOfKind = (kind: InternalKind): Role => KIND_ROLE[kind]

/**
 * Role of a step of an Inside diagram. The engine files convolutions under `linear` and pooling under
 * `elementwise`: the weight rank and the label tell them apart.
 */
export function roleOfNode(n: InternalNode): Role {
  if ((n.kind === 'linear' || n.kind === 'lookup') && n.params.some((p) => p.shape.length >= 3)) return 'conv'
  if (n.kind === 'elementwise' && /\bpool\b|^nearest|^Squeeze$/.test(n.label)) return 'pooling'
  return KIND_ROLE[n.kind]
}
