import katex from 'katex'
import { describe, expect, it } from 'vitest'
import { listLayerDefs } from '@/engine'
import { symbolsFor } from './explain'

/** Layers whose explanation is only a shape rule or a textbook activation: nothing to define. */
const NO_SYMBOLS = new Set(['Flatten', 'Reshape', 'Dropout', 'ReLU', 'ReLU6', 'Sigmoid', 'Tanh', 'GELU', 'SiLU', 'LeakyReLU', 'Softmax', 'Identity'])

describe('symbolsFor', () => {
  it('has a legend for every registered layer with symbolic formulas', () => {
    const missing = listLayerDefs().map((d) => d.type).filter((type) => !NO_SYMBOLS.has(type) && symbolsFor(type).length === 0)
    expect(missing).toEqual([])
  })

  it('the exempt list only names registered layers', () => {
    const types = new Set(listLayerDefs().map((d) => d.type))
    expect([...NO_SYMBOLS].filter((type) => !types.has(type))).toEqual([])
  })

  it('covers the symbols the review found missing', () => {
    const symbols = (type: string) => symbolsFor(type).map(([tex]) => tex)
    expect(symbols('ConvTranspose2d')).toContain('p_{out}')
    expect(symbols('Conv2d')).toEqual(expect.arrayContaining(['N', 'k_1, k_2']))
    expect(symbols('BatchNorm2d')).toContain('\\gamma, \\beta')
  })

  it('entries are unique, with non-empty TeX and meaning', () => {
    for (const { type } of listLayerDefs()) {
      const entries = symbolsFor(type)
      expect(new Set(entries.map(([tex]) => tex)).size, type).toBe(entries.length)
      for (const [tex, meaning] of entries) {
        expect(tex.trim(), type).not.toBe('')
        expect(meaning.trim(), type).not.toBe('')
        expect(() => katex.renderToString(tex, { throwOnError: true }), `${type}: ${tex}`).not.toThrow()
      }
    }
  })
})
