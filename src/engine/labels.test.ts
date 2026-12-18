import { describe, expect, it } from 'vitest'
import { listLayerDefs, runArchitecture } from './index'

describe('plain-text strings shown to the student', () => {
  it('RNN step labels contain no raw TeX', () => {
    const r = runArchitecture({
      version: 1,
      framework: 'pytorch',
      input: [32, 100, 128],
      layers: [{ id: 'a', type: 'LSTM', params: { hidden_size: 64, num_layers: 2, bidirectional: true } }],
    })
    const labels = r.layers[0].explain.flatMap((s) => s.steps.map((st) => st.label))
    expect(labels).toContain('Layer 1 (input size I₁ = D × output size = 2 × 64), per direction')
    expect(labels.filter((l) => /[\\{}]/.test(l))).toEqual([])
  })

  it('help texts are in English', () => {
    const help = listLayerDefs().flatMap((d) => d.params.map((p) => p.help ?? ''))
    expect(help.filter((h) => /\b(ou|Nombre|filtres)\b/.test(h))).toEqual([])
  })
})
