/** Map convolution, pooling, and upsampling constructors to engine parameters. */

import type { ParamValue } from '../../types'
import { fmtExpr, put, Unsup, type Args, type Spec } from './arguments'
import type { Expr } from './parser'

function convSpec(n: 1 | 2 | 3): Spec {
  return {
    type: `Conv${n}d`,
    sig: ['in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'dilation', 'groups', 'bias', 'padding_mode'],
    declared: [{ argument: 'in_channels', axis: 1 }],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      p.out_channels = a.int('out_channels', true)!
      p.kernel_size = a.ints('kernel_size', true)!
      put(p, 'stride', a.ints('stride'))
      const pad = a.raw('padding')
      if (pad?.k === 'str') {
        if (pad.v === 'valid') p.padding = 0
        else if (pad.v === 'same')
          throw new Unsup('padding="same" is not supported: enter an integer padding instead (for stride 1: p = d·(k−1)/2).')
        else throw new Unsup(`Unknown padding mode "${pad.v}".`)
      } else put(p, 'padding', a.ints('padding'))
      put(p, 'dilation', a.ints('dilation'))
      put(p, 'groups', a.int('groups'))
      put(p, 'bias', a.bool('bias'))
      const mode = a.str('padding_mode')
      if (mode && mode !== 'zeros') ctx.warn(`padding_mode="${mode}" is ignored (shapes are identical to zero padding).`)
      return p
    },
  }
}

function poolSpec(kind: 'Max' | 'Avg', n: 1 | 2 | 3): Spec {
  const max = kind === 'Max'
  return {
    type: `${kind}Pool${n}d`,
    sig: max
      ? ['kernel_size', 'stride', 'padding', 'dilation', 'return_indices', 'ceil_mode']
      : ['kernel_size', 'stride', 'padding', 'ceil_mode', 'count_include_pad', 'divisor_override'],
    ignore: ['divisor_override'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      p.kernel_size = a.ints('kernel_size', true)!
      // PyTorch: stride defaults to kernel_size (the catalog default is 2, so always be explicit).
      p.stride = a.ints('stride') ?? p.kernel_size
      put(p, 'padding', a.ints('padding'))
      if (max) put(p, 'dilation', a.ints('dilation'))
      put(p, 'ceil_mode', a.bool('ceil_mode'))
      if (!max) put(p, 'count_include_pad', a.bool('count_include_pad'))
      if (max && a.bool('return_indices')) ctx.warn('return_indices=True returns a tuple: only the pooled output is modelled.')
      return p
    },
  }
}

function adaptiveSpec(n: 1 | 2 | 3): Spec {
  return {
    type: `AdaptiveAvgPool${n}d`,
    sig: ['output_size'],
    build(a) {
      const e = a.raw('output_size')
      if (e?.k === 'seq' && e.items.some((i) => i.k === 'none')) throw new Unsup('output_size containing None is not supported.')
      return { output_size: a.ints('output_size', true)! }
    },
  }
}

function integerScale(a: Args): number | number[] {
  const e = a.raw('scale_factor')
  const bad = () => new Unsup(`Argument "scale_factor" must be a whole number, or one per dimension${e ? ` (got ${fmtExpr(e)})` : ''}.`)
  const whole = (x: Expr): number => {
    if (x.k !== 'num' || !Number.isInteger(x.v)) throw bad()
    return x.v
  }
  if (e === undefined || e.k === 'none') throw bad()
  return e.k === 'seq' ? e.items.map(whole) : whole(e)
}

function upsamplingSpec(mode: 'nearest' | 'bilinear'): Spec {
  return {
    type: 'Upsample',
    sig: ['size', 'scale_factor'],
    build(a) {
      const size = a.raw('size')
      if (size !== undefined && size.k !== 'none') throw new Unsup('A fixed output "size" is not supported: use scale_factor.')
      return { scale_factor: integerScale(a), mode }
    },
  }
}

export const SPATIAL_SPECS: Record<string, Spec> = {
  Conv1d: convSpec(1),
  Conv2d: convSpec(2),
  Conv3d: convSpec(3),
  ConvTranspose2d: {
    type: 'ConvTranspose2d',
    sig: ['in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'output_padding', 'groups', 'bias', 'dilation', 'padding_mode'],
    declared: [{ argument: 'in_channels', axis: 1 }],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      p.out_channels = a.int('out_channels', true)!
      p.kernel_size = a.ints('kernel_size', true)!
      for (const k of ['stride', 'padding', 'output_padding', 'dilation']) put(p, k, a.ints(k))
      put(p, 'groups', a.int('groups'))
      put(p, 'bias', a.bool('bias'))
      const mode = a.str('padding_mode')
      if (mode && mode !== 'zeros') ctx.warn(`padding_mode="${mode}" is ignored.`)
      return p
    },
  },
  MaxPool1d: poolSpec('Max', 1),
  MaxPool2d: poolSpec('Max', 2),
  MaxPool3d: poolSpec('Max', 3),
  AvgPool1d: poolSpec('Avg', 1),
  AvgPool2d: poolSpec('Avg', 2),
  AvgPool3d: poolSpec('Avg', 3),
  AdaptiveAvgPool1d: adaptiveSpec(1),
  AdaptiveAvgPool2d: adaptiveSpec(2),
  AdaptiveAvgPool3d: adaptiveSpec(3),
  Upsample: {
    type: 'Upsample',
    sig: ['size', 'scale_factor', 'mode', 'align_corners', 'recompute_scale_factor'],
    ignore: ['align_corners', 'recompute_scale_factor'],
    build(a) {
      const size = a.raw('size')
      if (size !== undefined && size.k !== 'none') throw new Unsup('A fixed output "size" is not supported: use scale_factor.')
      const p: Record<string, ParamValue> = { scale_factor: integerScale(a) }
      const mode = a.str('mode')
      if (mode !== undefined && mode !== 'nearest' && mode !== 'bilinear') throw new Unsup(`mode="${mode}" is not supported (only "nearest" and "bilinear").`)
      put(p, 'mode', mode)
      return p
    },
  },
  UpsamplingNearest2d: upsamplingSpec('nearest'),
  UpsamplingBilinear2d: upsamplingSpec('bilinear'),
}
