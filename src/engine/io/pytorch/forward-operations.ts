/** Lower tensor methods and functional PyTorch operations. */

import type { ParamValue } from '../../types'
import { bindArgs, Unsup, type Spec } from './arguments'
import { SPECS } from './constructors'
import { uniqueId, type Scope, type Acc } from './model'
import { isConstant, type Expr } from './parser'

const FUNCTIONAL: Record<string, Spec> = {
  relu: SPECS.ReLU,
  relu6: SPECS.ReLU6,
  gelu: SPECS.GELU,
  silu: SPECS.SiLU,
  sigmoid: SPECS.Sigmoid,
  tanh: SPECS.Tanh,
  softmax: { ...SPECS.Softmax, sig: ['dim', '_stacklevel', 'dtype'], ignore: ['_stacklevel', 'dtype'] },
  dropout: { ...SPECS.Dropout, sig: ['p', 'training', 'inplace'], ignore: ['training', 'inplace'] },
  max_pool2d: { ...SPECS.MaxPool2d, sig: ['kernel_size', 'stride', 'padding', 'dilation', 'ceil_mode', 'return_indices'] },
  avg_pool2d: SPECS.AvgPool2d,
  adaptive_avg_pool2d: SPECS.AdaptiveAvgPool2d,
  interpolate: { ...SPECS.Upsample, sig: [...SPECS.Upsample.sig, 'antialias'] },
  flatten: { ...SPECS.Flatten, build: (a) => ({ start_dim: a.int('start_dim') ?? 0, end_dim: a.int('end_dim') ?? -1 }) },
}

function appendLayer(acc: Acc, type: string, params: Record<string, ParamValue>) {
  acc.layers.push({ id: uniqueId(acc, undefined), type, params })
}

export function lowerOperation(
  sc: Scope,
  e: Extract<Expr, { k: 'call' }>,
  lower: (expression: Expr) => void,
  method?: string,
  receiverName?: string,
): void {
  const functional = /^(?:F|torch(?:\.nn\.functional)?|nn\.functional|functional)\.(\w+)$/.exec(e.fn)?.[1]
  if (method === 'view' || method === 'reshape' || e.fn === 'torch.reshape') {
    const bound = e.fn === 'torch.reshape' ? bindArgs(e, { ...SPECS.Flatten, sig: ['input', 'shape'] }, e.fn) : null
    const source = bound?.raw('input')
    if (bound) {
      if (!source || [...bound.m.keys()].some((k) => k !== 'input' && k !== 'shape'))
        throw new Unsup('torch.reshape requires an input tensor and a shape.')
      lower(source)
    } else if (e.args.some((arg) => arg.name || arg.star)) {
      throw new Unsup('Use a positional shape tuple or dimensions with view/reshape.')
    }
    const shapeArgs = bound ? [bound.raw('shape')] : e.args.map((arg) => arg.value)
    const dims = shapeArgs.length === 1 && shapeArgs[0]?.k === 'seq' ? shapeArgs[0].items : shapeArgs
    const batch = dims[0]
    const batchArg = batch?.k === 'call' ? batch.args[0] : undefined
    const inferBatch = batch?.k === 'num' && batch.int && batch.v === -1
    const batchSource = source?.k === 'name' ? source.name : receiverName
    const explicitBatch = batchSource !== undefined && batch?.k === 'call' && batch.fn === `${batchSource}.size` && batch.args.length === 1 &&
      !batchArg?.name && !batchArg?.star && batchArg?.value.k === 'num' && batchArg.value.v === 0
    if (!explicitBatch && !inferBatch)
      throw new Unsup('Use the current tensor batch size or -1 as the first reshape dimension.')
    const shape = dims.slice(1).map((d) => {
      if (d?.k !== 'num' || !d.int || !Number.isSafeInteger(d.v) || (d.v !== -1 && d.v < 1))
        throw new Unsup('Reshape dimensions after the batch must be positive integers or one -1.')
      return d.v
    })
    if (shape.length === 0 || shape.filter((d) => d === -1).length > (inferBatch ? 0 : 1))
      throw new Unsup('Use at least one reshape dimension after the batch, with at most one -1.')
    appendLayer(sc.acc, 'Reshape', { shape })
    return
  }

  if (method === 'mean' || e.fn === 'torch.mean') {
    const isFunction = method !== 'mean'
    const a = bindArgs(e, { ...SPECS.Flatten, sig: isFunction ? ['input', 'dim', 'keepdim'] : ['dim', 'keepdim'] }, e.fn)
    if ([...a.m.keys()].some((n) => !['input', 'dim', 'keepdim'].includes(n)))
      throw new Unsup('Only dim and keepdim are supported for spatial mean.')
    const dims = a.ints('dim', true)
    const keep = a.bool('keepdim')
    if (!Array.isArray(dims) || !['2,3', '-2,-1'].includes([...dims].sort((a, b) => a - b).join(',')))
      throw new Unsup('Only mean over the two spatial dimensions of a 2D feature map is supported.')
    if (isFunction) {
      const source = a.raw('input')
      if (!source) throw new Unsup('torch.mean requires an input tensor.')
      lower(source)
    }
    appendLayer(sc.acc, 'AdaptiveAvgPool2d', { output_size: 1 })
    if (!keep) appendLayer(sc.acc, 'Flatten', { start_dim: 1 })
    return
  }

  const spec = method === 'flatten' ? FUNCTIONAL.flatten : functional && Object.hasOwn(FUNCTIONAL, functional) ? FUNCTIONAL[functional] : undefined
  if (!spec) throw new Unsup(`Call "${e.fn}" is unsupported in a straight-line forward().`)
  const a = bindArgs(e, method ? spec : { ...spec, sig: ['input', ...spec.sig] }, e.fn)
  if (!method) {
    const source = a.raw('input')
    if (!source) throw new Unsup(`${e.fn} requires an input tensor.`)
    lower(source)
    a.m.delete('input')
  }
  for (const [name, value] of a.m) {
    const trainingMode = functional === 'dropout' && name === 'training' && value.k === 'name' && value.name === 'self.training'
    if (!spec.sig.includes(name) || (!isConstant(value) && !trainingMode))
      throw new Unsup(value.k === 'bad' ? value.reason : `Argument "${name}" of ${e.fn} must be a supported static value.`)
  }
  if (functional === 'max_pool2d' && a.bool('return_indices'))
    throw new Unsup('max_pool2d with return_indices=True returns multiple tensors.')
  if (functional === 'softmax') a.int('dim', true)
  if (functional === 'interpolate' && a.bool('antialias'))
    throw new Unsup('interpolate with antialias=True is not supported.')
  const params = spec.build(a, { warn: () => {}, checkInput: () => {}, resolveLayer: () => { throw new Unsup('Expected a tensor operation.') } })
  if (spec.type === 'Flatten' && params.start_dim === 0)
    throw new Unsup('Flatten from dimension 0 merges the batch. Use start_dim=1 to keep it.')
  appendLayer(sc.acc, spec.type, params)
}
