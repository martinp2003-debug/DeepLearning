/** Report differences between registered parameter storage and traced calls. */

import type { LayerInstance } from '../../types'
import { moduleListItems } from './constructors'
import type { Acc } from './model'
import type { Expr } from './parser'

export interface Invocation {
  name: string
  count: number
  batchFirstRecurrent: boolean
  parameterized: boolean
}

/** A conservative check for stored weights or buffers supported by the importer. */
export function storesParameters({ type, params }: LayerInstance) {
  if (type.startsWith('BatchNorm') || type === 'InstanceNorm2d')
    return params.affine !== false || params.track_running_stats === true ||
      (type.startsWith('BatchNorm') && params.track_running_stats !== false)
  if (type === 'LayerNorm') return params.elementwise_affine !== false
  if (type === 'GroupNorm') return params.affine !== false
  return /^(Linear|Conv|RNN|GRU|LSTM|Embedding|MultiheadAttention|Transformer)/.test(type)
}

export function reportInventory(acc: Acc, calls: Map<Expr, Invocation>) {
  const reported = new Set<Expr>()
  for (const [name, module] of acc.modules) {
    if (reported.has(module) || !acc.inventory.get(name)?.some(storesParameters)) continue
    reported.add(module)
    const count = calls.get(module)?.count ?? 0
    const items = moduleListItems(module)
    if (items) {
      if (items.some((item) => !calls.has(item)))
        acc.parameterWarnings.push(`${name} has entries unused in forward(). The displayed total can omit their registered parameters and buffers.`)
      continue
    }
    if (count === 0)
      acc.parameterWarnings.push(`${name} is registered but unused in forward(). Its parameters and buffers are excluded from the displayed total.`)
  }
  for (const { name, count, parameterized } of calls.values()) {
    if (count > 1 && parameterized)
      acc.parameterWarnings.push(`${name} is called ${count} times in forward() with shared weights or buffers. The displayed total counts them once per call.`)
  }
}
