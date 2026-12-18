import katex from 'katex'
import { describe, expect, it } from 'vitest'
import fixtures from '../../../tests/fixtures/torch-vision.json'
import { visionPresets } from '../../presets/vision'
import { type InternalGraph, type LayerInstance, internalsParamTotal, runArchitecture } from '../index'
import { ownedTensorCounts } from '../internals'
import { parsePyTorch } from '../io/pytorch'

function compute(type: string, input: number[], params: LayerInstance['params'] = {}) {
  return runArchitecture({ version: 1, framework: 'pytorch', input, layers: [{ id: 'vision', type, params }] }).layers[0]
}

describe('vision composites', () => {
  it.each([
    ['BasicBlock', [1, 64, 15, 17], {}, [1, 64, 15, 17], 73_984],
    ['Bottleneck', [1, 64, 15, 17], { stride: 2 }, [1, 256, 8, 9], 75_008],
    ['InvertedResidual', [1, 16, 15, 17], { out_channels: 16, expansion: 1 }, [1, 16, 15, 17], 464],
    ['Inception', [1, 192, 15, 17], {}, [1, 256, 15, 17], 164_064],
    ['FPN', [1, 256, 15, 17], {}, [1, 256, 15, 17], 3_344_384],
    ['RPN', [1, 16, 15, 17], {}, [1, 16, 15, 17], 2_575],
    ['RoIHeads', [1, 4, 15, 17], { classes: 3, box_hidden: 8, proposals: 2 }, [1, 2, 3], 1_783],
    ['RetinaNetHead', [1, 16, 15, 17], { classes: 3, depth: 1 }, [1, 27, 15, 17], 13_775],
    ['YOLOv1Head', [1, 16, 2, 2], { classes: 3, grid_size: 2, hidden: 8 }, [1, 2, 2, 13], 988],
    ['UNetClassic', [1, 1, 32, 36], { base_channels: 2, depth: 1, classes: 3 }, [1, 3, 16, 20], 437],
  ] as const)('%s shape, parameter count and ownership', (type, input, params, output, total) => {
    const result = compute(type, [...input], params)
    expect(result.error).toBeNull()
    expect(result.output).toEqual(output)
    expect(result.trainable).toBe(total)
    expect(internalsParamTotal(result.internals!)).toBe(result.trainable + result.nonTrainable)
    expect(ownedTensorCounts(result.internals!)).toEqual(new Map(result.params.map((group) => [group.name, group.count])))
  })

  it.each(['BasicBlock', 'Bottleneck', 'InvertedResidual', 'Inception', 'FPN', 'RPN', 'RoIHeads', 'RetinaNetHead', 'YOLOv1Head', 'UNetClassic'])(
    '%s requires an image feature map', (type) => expect(compute(type, [1, 8, 8]).error).toMatch(/expects \(N, C, H, W\)/),
  )

  it('rejects invalid shortcuts, depthwise kernels, detector taps, grids and U-Net crops', () => {
    const input = [1, 64, 8, 8]
    expect(compute('Bottleneck', input, { shortcut: 'identity' }).error).toContain('identity shortcut')
    expect(compute('Bottleneck', input, { planes: 1, width_per_group: 1 }).error).toContain('width is zero')
    expect(compute('InvertedResidual', input, { kernel_size: 4 }).error).toContain('must be odd')
    expect(compute('FPN', input, { resnet50_tail: true }).error).toContain('256-channel')
    expect(compute('YOLOv1Head', input).error).toContain('7×7')
    expect(compute('UNetClassic', input).error).toContain('kernel')
  })

  it('changes RoI activations with the proposal count and shares the same parameters', () => {
    const input = [2, 16, 31, 33]
    const first = compute('RoIHeads', input, { mask: true, proposals: 4 })
    const second = compute('RoIHeads', input, { mask: true, proposals: 19 })
    expect(first.output).toEqual([2, 4, 91])
    expect(second.output).toEqual([2, 19, 91])
    expect(first.params).toEqual(second.params)
    expect(first.internals!.graphs[0].nodes.find((n) => n.id === 'mask')?.shapes).toEqual([[2, 4, 91, 28, 28]])
  })
})

function findShapes(graph: InternalGraph, id: string): number[][] | undefined {
  for (const node of graph.nodes) {
    if (node.id === id) return node.shapes
    const child = node.detail && findShapes(node.detail, id)
    if (child) return child
  }
}

describe(`torch ${fixtures.torch} / torchvision ${fixtures.torchvision} vision preset fixtures`, () => {
  it.each(visionPresets.map((preset) => [preset.id, preset] as const))('%s', (id, preset) => {
    const fixture = fixtures.cases[id as keyof typeof fixtures.cases]
    const result = runArchitecture(preset.architecture)
    expect(preset.architecture.input).toEqual(fixture.input)
    expect(result.errors).toEqual([])
    expect(result.output).toEqual(fixture.output)
    expect(result.totalTrainable).toBe(fixture.trainable)
    expect(result.totalNonTrainable).toBe(fixture.buffers + fixture.parameters - fixture.trainable)
    expect(result.layers.map(({ output, trainable, nonTrainable }) => ({ output, trainable, nonTrainable }))).toEqual(fixture.layers)
    for (const [layerId, shapes] of Object.entries(fixture.auxiliaries)) {
      const graph = result.layers.find((layer) => layer.id === layerId)!.internals!.graphs[0]
      for (const [nodeId, shape] of Object.entries(shapes)) {
        expect(findShapes(graph, nodeId), nodeId).toContainEqual(shape)
      }
    }
    for (const layer of result.layers) {
      if (!layer.internals) continue
      expect(internalsParamTotal(layer.internals)).toBe(layer.trainable + layer.nonTrainable)
      expect(ownedTensorCounts(layer.internals)).toEqual(new Map(layer.params.map((group) => [group.name, group.count])))
      for (const section of layer.explain) {
        for (const { formula, substitution, result } of section.steps) {
          for (const tex of [formula, substitution, result]) if (tex) katex.renderToString(tex, { throwOnError: true })
        }
      }
    }
  })
})

it('imports ReLU6 and points complete torchvision factories to their preset', () => {
  expect(parsePyTorch('model = nn.Sequential(nn.ReLU6(inplace=True))').layers[0]?.type).toBe('ReLU6')
  const top = parsePyTorch('model = torchvision.models.resnet50(weights=None)')
  expect(top.layers).toEqual([])
  expect(top.unsupported[0]?.reason).toContain('ResNet-50 preset')
  expect(parsePyTorch('m = nn.Sequential(torchvision.models.detection.maskrcnn_resnet50_fpn())').unsupported[0]?.reason).toContain('Mask R-CNN preset')
})
