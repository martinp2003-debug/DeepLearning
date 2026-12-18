import { describe, expect, it } from 'vitest'
import { getLayerDef, listLayerDefs, runArchitecture, type InternalGraph, type InternalNode } from '@/engine'
import { presets } from '@/presets'
import { ROLES, isOpenable, roleOf, roleOfNode } from './palette'

const nodesOf = (g: InternalGraph): InternalNode[] => g.nodes.flatMap((n) => [n, ...(n.detail ? nodesOf(n.detail) : [])])
const presetLayers = presets.flatMap((p) => runArchitecture(p.architecture).layers)

describe('colour code', () => {
  it('gives every role its own colour', () => {
    const colors = Object.values(ROLES).map((r) => r.color)
    expect(new Set(colors).size).toBe(colors.length)
  })

  it('never draws a composite block like the operation it contains', () => {
    expect(roleOf('Conv2d')).toBe('conv')
    expect(roleOf('Bottleneck')).toBe('open')
    expect(roleOf('Bottleneck', ['Bottleneck'])).toBe('key')
    expect(roleOf('Conv2d', ['Bottleneck'])).toBe('conv')
  })

  it('separates the simple operations', () => {
    expect(['Linear', 'MaxPool2d', 'Upsample', 'LeakyReLU', 'Softmax', 'BatchNorm2d', 'Flatten', 'Dropout'].map((t) => roleOf(t)))
      .toEqual(['linear', 'pooling', 'pooling', 'activation', 'activation', 'norm', 'fixed', 'fixed'])
  })

  it('marks as openable exactly the layers the engine gives a diagram for', () => {
    const inputs = [[2, 16], [2, 8, 16], [2, 16, 16, 16], [2, 4, 64, 64], [2, 16, 8, 8, 8], [1, 1024, 7, 7], [1, 1, 572, 572]]
    const opens = new Map<string, boolean>(presetLayers.map((l) => [l.type, !!l.internals]))
    for (const def of listLayerDefs()) {
      const params = Object.fromEntries(def.params.map((p) => [p.key, p.default]))
      for (const input of inputs) {
        if (opens.has(def.type)) break
        const [l] = runArchitecture({ version: 1, framework: 'pytorch', input, layers: [{ id: 'a', type: def.type, params }] }).layers
        if (!l.error) opens.set(def.type, !!l.internals)
      }
      expect(opens.has(def.type), `${def.type} never computed`).toBe(true)
      expect(isOpenable(def.type), def.type).toBe(opens.get(def.type))
    }
  })

  it('uses the same colours inside a block as in the network', () => {
    const nodes = presetLayers.flatMap((l) => (l.internals?.graphs ?? []).flatMap(nodesOf))
    const role = (label: string) => roleOfNode(nodes.find((n) => n.label === label)!)
    expect(role('3×3 conv')).toBe('conv')
    expect(role('Fully connected')).toBe('linear')
    expect(role('3×3 max pool')).toBe('pooling')
    expect(role('ReLU')).toBe('activation')
    expect(role('Batch norm')).toBe('norm')
    for (const n of nodes) if (n.detail) expect(roleOfNode(n), n.label).toBe('open')
  })

  it('knows every registered layer', () => {
    const fixed = listLayerDefs().map((d) => d.type).filter((t) => roleOf(t) === 'fixed')
    expect(fixed.every((t) => getLayerDef(t) && /^(Flatten|Reshape|Dropout\w*|PositionalEncoding|Identity)$/.test(t)), fixed.join(', ')).toBe(true)
  })
})
