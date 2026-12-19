import { describe, expect, it } from 'vitest'
import { runArchitecture } from '@/engine'
import type { Architecture } from '@/engine'
import { boxDims, computeLayout, INPUT_ID, isMarkerType, scaleDim, shapeLabel } from './layout'

describe('scaleDim', () => {
  it('is monotonic above 1024 and finite for extreme dimensions', () => {
    const sizes = [1, 3, 10, 128, 512, 1024, 3136, 10_000, 1_000_000, Number.MAX_VALUE].map(scaleDim)
    for (let i = 1; i < sizes.length; i++) expect(sizes[i]).toBeGreaterThan(sizes[i - 1])
    expect(Number.isFinite(sizes.at(-1))).toBe(true)
    expect(scaleDim(0)).toBe(scaleDim(1))
    expect(scaleDim(Number.NaN)).toBe(scaleDim(1))
    expect(scaleDim(Infinity)).toBe(scaleDim(1))
    expect(scaleDim(-8)).toBe(scaleDim(1))
  })

  it('renders spatial halving and vector narrowing with visibly distinct sizes', () => {
    for (const dimensions of [[128, 64, 30, 14], [3136, 512, 10]]) {
      const sizes = dimensions.map(scaleDim)
      for (let i = 1; i < sizes.length; i++) expect(sizes[i] / sizes[i - 1]).toBeLessThan(0.85)
    }
  })
})

describe('boxDims', () => {
  it('maps (C,H,W) to width/height/depth', () => {
    const b = boxDims([64, 32, 128])
    expect(b.w).toBeCloseTo(scaleDim(64))
    expect(b.h).toBeCloseTo(scaleDim(32))
    expect(b.d).toBeCloseTo(scaleDim(128))
  })
  it('makes a slab for sequences and a thin bar for vectors', () => {
    const seq = boxDims([50, 512])
    expect(seq.d).toBeCloseTo(scaleDim(50))
    expect(seq.h).toBeCloseTo(scaleDim(512))
    const bar = boxDims([10])
    expect(bar.h).toBeCloseTo(scaleDim(10))
    expect(bar.w).toBeLessThan(0.5)
  })
  it('merges (D,H) for 5D tensors', () => {
    expect(boxDims([4, 8, 16, 16]).h).toBeCloseTo(scaleDim(8 * 16))
  })
})

describe('markers', () => {
  it('flags shape-preserving layers', () => {
    for (const t of ['ReLU', 'Dropout', 'BatchNorm2d', 'LayerNorm', 'Softmax']) expect(isMarkerType(t)).toBe(true)
    for (const t of ['Conv2d', 'Linear', 'Flatten', 'LSTM']) expect(isMarkerType(t)).toBe(false)
  })
})

// Conv-only network: pooling/classic layers may live on another branch.
const referenceCnn: Architecture = {
  version: 1,
  framework: 'pytorch',
  input: [16, 3, 128, 128],
  layers: [
    { id: 'c1', type: 'Conv2d', params: { out_channels: 64, kernel_size: 7, stride: 1, padding: 3 } },
    { id: 'c2', type: 'Conv2d', params: { out_channels: 32, kernel_size: 5, stride: 2, padding: 0 } },
    { id: 'c3', type: 'Conv2d', params: { out_channels: 16, kernel_size: 3, stride: 1, padding: 0 } },
  ],
}

describe('computeLayout', () => {
  it('places input first then one block per layer, left to right without overlap', () => {
    const r = runArchitecture(referenceCnn)
    const l = computeLayout(r)
    expect(l.truncated).toBeNull()
    expect(l.blocks).toHaveLength(referenceCnn.layers.length + 1)
    expect(l.blocks[0].id).toBe(INPUT_ID)
    expect(l.blocks[0].shape).toEqual([3, 128, 128])
    expect(l.sourceInput).toBe(false)
    expect(l.transformers.size).toBe(0)
    expect(l.blocks.every((block) => block.z === 0)).toBe(true)
    for (let i = 1; i < l.blocks.length; i++) {
      const a = l.blocks[i - 1]
      const b = l.blocks[i]
      expect(b.x - b.w / 2).toBeGreaterThan(a.x + a.w / 2)
      expect(b.y).toBeCloseTo(b.h / 2)
    }
  })
  it('stops before the first failing layer', () => {
    const r = runArchitecture({
      ...referenceCnn,
      layers: [referenceCnn.layers[0], { id: 'bad', type: 'Conv2d', params: { kernel_size: 999 } }, referenceCnn.layers[1]],
    })
    const l = computeLayout(r)
    expect(l.blocks.map((b) => b.id)).toEqual([INPUT_ID, 'c1'])
    expect(l.truncated?.index).toBe(1)
  })

  it.each([
    ['U-Net (2015)', 'UNetClassic', [1, 1, 572, 604]],
    ['SD v1.5 U-Net', 'UNet2D', [1, 4, 64, 64]],
  ] as const)('turns %s 90 degrees from the input and the target', (_name, type, input) => {
    const r = runArchitecture({ version: 1, framework: 'pytorch', input: [...input], layers: [{ id: 'unet', type, params: {} }] })
    const layout = computeLayout(r, { name: 'cross-entropy', against: { title: 'Target', detail: 'The true class' } })
    const [image, unet] = layout.blocks
    const normal = boxDims(unet.shape)
    expect(image).toMatchObject(boxDims(image.shape))
    expect(unet).toMatchObject({ w: normal.d, h: normal.h, d: normal.w })
    expect(unet).not.toHaveProperty('yaw')
    const ghost = layout.loss!.ghost
    expect(ghost).toMatchObject(normal)
    expect(layout.loss!.from).toBeCloseTo(unet.x + unet.w / 2)
    expect(layout.loss!.to).toBeCloseTo(ghost.x - ghost.w / 2)
    expect(layout.max[0]).toBeCloseTo(ghost.x + ghost.w / 2)
    expect(image.x + image.w / 2 + 0.9).toBeCloseTo(unet.x - unet.w / 2)
  })

  it('uses the tensor dimensions for reconstruction targets after a final activation', () => {
    const arch = { ...referenceCnn, layers: [...referenceCnn.layers, { id: 'output', type: 'Sigmoid', params: {} }] }
    const layout = computeLayout(runArchitecture(arch), { name: 'reconstruction', against: { title: 'Target', detail: 'input' } })
    const last = layout.blocks.at(-1)!
    expect(last.marker).toBe(true)
    expect(layout.loss?.ghost).toMatchObject(boxDims(last.shape))
  })

  it('keeps ordinary CNNs unturned', () => {
    for (const arch of [referenceCnn]) {
      const layout = computeLayout(runArchitecture(arch), { name: 'cross-entropy', against: { title: 'Target', detail: 'x' } })
      for (const b of layout.blocks.filter((b) => !b.marker)) expect(b).toMatchObject(boxDims(b.shape))
    }
  })

  it('carries the full spatial face through the marker before a convolution', () => {
    const r = runArchitecture({
      version: 1, framework: 'pytorch', input: [1, 4, 128],
      layers: [
        { id: 'norm', type: 'BatchNorm1d', params: {} },
        { id: 'activation', type: 'ReLU', params: {} },
        { id: 'c1', type: 'Conv1d', params: { out_channels: 8, kernel_size: 3 } },
      ],
    })
    const [source, norm, activation] = computeLayout(r).blocks
    expect(source).toMatchObject(boxDims([4, 128], true))
    expect(norm.spatialMarker).toBe(false)
    expect(activation).toMatchObject({ spatialMarker: true, h: source.h, d: source.d })
    expect(activation.w).toBeLessThan(source.w)
  })
})

describe('loss link', () => {
  const info = { name: 'cross-entropy', against: { title: 'Target', detail: 'the true class' } }
  it('faces the output with a ghost of the same size, inside the framed bounds', () => {
    const l = computeLayout(runArchitecture(referenceCnn), info)
    const { w, h, d, x, y } = l.blocks[l.blocks.length - 1]
    expect(l.loss!.ghost).toMatchObject({ w, h, d, y })
    expect(l.loss!.from).toBeCloseTo(x + w / 2)
    expect(l.loss!.to).toBeGreaterThan(l.loss!.from)
    expect(l.max[0]).toBeCloseTo(l.loss!.ghost.x + w / 2)
    // The error travels back over every block.
    for (const b of l.blocks) expect(l.loss!.returnY).toBeGreaterThan(b.h)
    expect(l.max[1]).toBe(l.loss!.returnY)
  })
  it('is absent without a known loss, without layers and after an error', () => {
    expect(computeLayout(runArchitecture(referenceCnn)).loss).toBeNull()
    expect(computeLayout(runArchitecture({ ...referenceCnn, layers: [] }), info).loss).toBeNull()
    const bad = { ...referenceCnn, layers: [{ id: 'bad', type: 'Conv2d', params: { kernel_size: 999 } }] }
    expect(computeLayout(runArchitecture(bad), info).loss).toBeNull()
  })
})

describe('shapeLabel', () => {
  it('joins with ×', () => {
    expect(shapeLabel([64, 128, 128])).toBe('(64×128×128)')
  })
})

describe('Transformer branches', () => {
  const info = { name: 'cross-entropy per word', against: { title: 'Target', detail: 'the correct next word' } }
  const model: Architecture = {
    version: 1,
    framework: 'pytorch',
    input: [2, 64, 256],
    layers: [
      { id: 'position', type: 'PositionalEncoding', params: { max_len: 64 } },
      { id: 'transformer', type: 'Transformer', params: { nhead: 8, num_encoder_layers: 2, num_decoder_layers: 4, tgt_len: 48 } },
      { id: 'head', type: 'Linear', params: { out_features: 10_000 } },
    ],
  }

  it('keeps the encoder in the source lane and uses the decoder as the canonical layer block', () => {
    const layout = computeLayout(runArchitecture(model), info)
    const [input, position, decoder, head] = layout.blocks
    const branch = layout.transformers.get('transformer')!
    expect(layout.sourceInput).toBe(true)
    expect(layout.blocks.map((block) => block.id)).toEqual([INPUT_ID, 'position', 'transformer', 'head'])
    expect(branch.decoder).toBe(decoder)
    expect(branch.encoder).toMatchObject({ shape: [64, 256], z: position.z, d: scaleDim(64) })
    expect(input.z).toBe(position.z)
    expect(decoder).toMatchObject({ shape: [48, 256], z: head.z, d: scaleDim(48) })
    expect(decoder.z - decoder.d / 2).toBeGreaterThan(branch.encoder.z + branch.encoder.d / 2)
    expect(branch.shiftedTarget).toMatchObject({ shape: decoder.shape, d: decoder.d, z: decoder.z })
    expect(branch.shiftedTarget.x).toBeLessThan(decoder.x)
    expect(branch.encoderLayers).toBe(2)
    expect(branch.decoderLayers).toBe(4)
  })

  it('connects memory, the shifted input, feedback and Loss inside the layout bounds', () => {
    const layout = computeLayout(runArchitecture(model), info)
    const { memory, targetInput, feedback, encoder, decoder, shiftedTarget, shell } = layout.transformers.get('transformer')!
    const head = layout.blocks.at(-1)!
    expect(memory[0][0]).toBeCloseTo(encoder.x + encoder.w / 2)
    expect(memory[2][0]).toBeCloseTo(decoder.x - decoder.w / 2)
    expect(memory[0][2]).toBeLessThan(memory[2][2])
    expect(targetInput.map((point) => point[2])).toEqual([decoder.z, decoder.z])
    expect(feedback.output).toBe(head)
    expect(feedback.curve[0][0]).toBe(head.x)
    expect(feedback.curve[3][0]).toBe(shiftedTarget.x)
    expect(layout.loss!.from).toBeCloseTo(head.x + head.w / 2)
    expect(layout.loss!.ghost).toMatchObject({ z: decoder.z, d: head.d })
    const boxes = [...layout.blocks, encoder, shiftedTarget, layout.loss!.ghost]
    const extents = boxes.flatMap(({ x, z, w, h, d }) => [[x - w / 2, 0, z - d / 2], [x + w / 2, h, z + d / 2]])
    expect(shiftedTarget.x + shiftedTarget.w / 2).toBeLessThan(shell.min[0])
    for (const block of [encoder, decoder]) {
      expect(block.x - block.w / 2).toBeGreaterThan(shell.min[0])
      expect(block.x + block.w / 2).toBeLessThan(shell.max[0])
      expect(block.z - block.d / 2).toBeGreaterThan(shell.min[2])
      expect(block.z + block.d / 2).toBeLessThan(shell.max[2])
      expect(block.h).toBeLessThan(shell.max[1])
    }
    for (const point of [...extents, ...memory, ...targetInput, ...feedback.curve, shell.min, shell.max]) {
      point.forEach((value, i) => {
        expect(value).toBeGreaterThanOrEqual(layout.min[i] - 1e-8)
        expect(value).toBeLessThanOrEqual(layout.max[i] + 1e-8)
      })
    }
  })

  it('draws token targets as one ID per position and keeps prediction logits on the decoder lane', () => {
    const layout = computeLayout(runArchitecture(model), { ...info, against: { ...info.against, kind: 'token-ids' } })
    const scores = layout.blocks.at(-1)!
    expect(layout.loss?.ghost).toMatchObject({ d: scores.d, z: scores.z, h: scaleDim(1) })
    expect(layout.loss?.outputY).toBe(scores.y)
  })

  it('uses the decoder for feedback and Loss when the Transformer is terminal', () => {
    const layout = computeLayout(runArchitecture({ ...model, layers: model.layers.slice(0, 2) }), info)
    const decoder = layout.blocks.at(-1)!
    expect(layout.transformers.get('transformer')!.feedback.output).toBe(decoder)
    expect(layout.loss!.from).toBeCloseTo(decoder.x + decoder.w / 2)
    expect(layout.loss!.ghost.z).toBe(decoder.z)
  })

  it('uses the previous decoder as the next encoder input without sharing feedback heads', () => {
    const [position, transformer, head] = model.layers
    const layout = computeLayout(runArchitecture({
      ...model,
      layers: [position, transformer, { ...transformer, id: 'later', params: { ...transformer.params, tgt_len: 24 } }, head],
    }))
    const first = layout.transformers.get('transformer')!
    const later = layout.transformers.get('later')!
    expect(first.feedback.output).toBe(first.decoder)
    expect(later.encoder).toMatchObject({ shape: [48, 256], z: first.decoder.z })
    expect(later.decoder.shape).toEqual([24, 256])
    expect(later.feedback.output.id).toBe('head')
  })

  it('stops at failures before or at the Transformer without drawing a branch or Loss', () => {
    for (const [input, failed] of [[[2, 64], 0], [[2, 64, 255], 1]] as const) {
      const layout = computeLayout(runArchitecture({ ...model, input: [...input] }), info)
      expect(layout.sourceInput).toBe(true)
      expect(layout.truncated?.index).toBe(failed)
      expect(layout.blocks).toHaveLength(failed + 1)
      expect(layout.transformers.size).toBe(0)
      expect(layout.loss).toBeNull()
    }
  })
})

import { hashSeed, rng, sketchBoxEdges } from './sketch'

describe('sketch', () => {
  it('is deterministic and produces 2 strokes x 12 edges', () => {
    const a = sketchBoxEdges([0, 1, 0], [2, 2, 2], 'c1', 2, 0.03)
    const b = sketchBoxEdges([0, 1, 0], [2, 2, 2], 'c1', 2, 0.03)
    expect(a).toEqual(b)
    expect(a.length).toBe(2 * 12 * 6)
    expect(sketchBoxEdges([0, 1, 0], [2, 2, 2], 'c2', 2, 0.03)).not.toEqual(a)
  })
  it('rng stays in [0,1)', () => {
    const r = rng(hashSeed('x'))
    for (let i = 0; i < 100; i++) {
      const v = r()
      expect(v).toBeGreaterThanOrEqual(0)
      expect(v).toBeLessThan(1)
    }
  })
})
