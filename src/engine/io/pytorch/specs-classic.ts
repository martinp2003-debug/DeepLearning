/** Map dense, shape, normalization, activation, and dropout constructors to engine parameters. */

import type { ParamValue } from '../../types'
import { put, Unsup, type Spec } from './arguments'

function bnSpec(n: 1 | 2 | 3, type = `BatchNorm${n}d`): Spec {
  const batch = type.startsWith('BatchNorm')
  return {
    type,
    sig: ['num_features', 'eps', 'momentum', 'affine', 'track_running_stats', 'device', 'dtype'],
    declared: [{ argument: 'num_features', axis: 1 }],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      put(p, 'eps', a.float('eps'))
      if (a.raw('momentum')?.k === 'none') ctx.warn('momentum=None (cumulative average) is not modelled; default used.')
      else put(p, 'momentum', a.float('momentum'))
      put(p, 'affine', a.bool('affine'))
      put(p, 'track_running_stats', a.bool('track_running_stats'))
      if (batch) {
        put(p, 'bias', a.bool('bias'))
        if (p.track_running_stats !== false)
          ctx.warn('Buffer totals include running_mean and running_var. The scalar num_batches_tracked is excluded by the app convention.')
      }
      return p
    },
  }
}

function dropoutSpec(name: string): Spec {
  return {
    type: 'Dropout',
    sig: ['p', 'inplace'],
    ignore: ['inplace'],
    build(a, ctx) {
      if (name !== 'Dropout') ctx.warn(`${name} is imported as Dropout (same output shape, no parameters).`)
      const p: Record<string, ParamValue> = {}
      put(p, 'p', a.float('p'))
      return p
    },
  }
}

function simple(type: string, sig: string[] = ['inplace'], ignore: string[] = ['inplace']): Spec {
  return { type, sig, ignore, build: () => ({}) }
}

export const CLASSIC_SPECS: Record<string, Spec> = {
  Linear: {
    type: 'Linear',
    sig: ['in_features', 'out_features', 'bias'],
    declared: [{ argument: 'in_features', axis: -1 }],
    build(a) {
      const p: Record<string, ParamValue> = { out_features: a.int('out_features', true)! }
      put(p, 'bias', a.bool('bias'))
      return p
    },
  },
  Flatten: {
    type: 'Flatten',
    sig: ['start_dim', 'end_dim'],
    build(a) {
      const p: Record<string, ParamValue> = {}
      put(p, 'start_dim', a.int('start_dim'))
      put(p, 'end_dim', a.int('end_dim'))
      return p
    },
  },
  Unflatten: {
    type: 'Reshape',
    sig: ['dim', 'unflattened_size'],
    build(a, ctx) {
      const dim = a.int('dim', true)!
      if (dim !== 1) throw new Unsup(`Only dim = 1 can be imported (got ${dim}): the app's Reshape layer rebuilds every dimension after the batch.`)
      const size = a.ints('unflattened_size', true)!
      ctx.warn('imported as Reshape, which is the same for a (N, F) input.')
      return { shape: size }
    },
  },
  GroupNorm: {
    type: 'GroupNorm',
    sig: ['num_groups', 'num_channels', 'eps', 'affine'],
    declared: [{ argument: 'num_channels', axis: 1 }],
    build(a) {
      const p: Record<string, ParamValue> = { num_groups: a.int('num_groups', true)! }
      put(p, 'eps', a.float('eps'))
      put(p, 'affine', a.bool('affine'))
      return p
    },
  },
  InstanceNorm2d: bnSpec(2, 'InstanceNorm2d'),
  SiLU: simple('SiLU'),
  Identity: { type: 'Identity', sig: [], build: () => ({}) },
  Dropout: dropoutSpec('Dropout'),
  Dropout1d: dropoutSpec('Dropout1d'),
  Dropout2d: dropoutSpec('Dropout2d'),
  Dropout3d: dropoutSpec('Dropout3d'),
  ReLU: simple('ReLU'),
  ReLU6: simple('ReLU6'),
  Sigmoid: simple('Sigmoid', []),
  Tanh: simple('Tanh', []),
  GELU: simple('GELU', ['approximate'], ['approximate']),
  LeakyReLU: {
    type: 'LeakyReLU',
    sig: ['negative_slope', 'inplace'],
    ignore: ['inplace'],
    build(a) {
      const p: Record<string, ParamValue> = {}
      put(p, 'negative_slope', a.float('negative_slope'))
      return p
    },
  },
  Softmax: {
    type: 'Softmax',
    sig: ['dim'],
    build(a) {
      const p: Record<string, ParamValue> = {}
      put(p, 'dim', a.int('dim'))
      return p
    },
  },
  BatchNorm1d: bnSpec(1),
  BatchNorm2d: bnSpec(2),
  BatchNorm3d: bnSpec(3),
  LayerNorm: {
    type: 'LayerNorm',
    sig: ['normalized_shape', 'eps', 'elementwise_affine', 'bias'],
    ignore: ['eps'],
    build(a, ctx) {
      const shape = a.ints('normalized_shape', true)!
      const dims = Array.isArray(shape) ? shape.length : 1
      ctx.checkInput('normalized_shape', -dims, shape)
      const p: Record<string, ParamValue> = { normalized_dims: dims }
      put(p, 'elementwise_affine', a.bool('elementwise_affine'))
      put(p, 'bias', a.bool('bias'))
      return p
    },
  },
}
