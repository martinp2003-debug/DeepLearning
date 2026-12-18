import { describe, expect, it } from 'vitest'
import { bytesFor } from '@/engine'
import { fmtCount, formatMB, formatMBExact, formatMiB, joinSteps, texToPlain } from './format'

describe('extension/format', () => {
  it('formats integer counts with regular spaces', () => {
    expect(fmtCount(0)).toBe('0')
    expect(fmtCount(1676602)).toBe('1 676 602')
  })

  it('formats decimal MB with 2 decimals (3 below 1 MB) and keeps exact value for tooltips', () => {
    expect(formatMB(0)).toBe('0 MB')
    expect(formatMB(bytesFor(1676602, 'fp32'))).toBe('6.71 MB')
    expect(formatMB(4_883_200_336)).toBe('4883.2 MB')
    expect(formatMB(123_456)).toBe('0.123 MB')
    expect(formatMB(10)).toBe('< 0.001 MB')
    expect(formatMBExact(bytesFor(1676602, 'fp32'))).toBe('6.706408 MB (6 706 408 bytes)')
    expect(formatMB(4_000_000)).toBe('4 MB')
    expect(formatMB(1_250_000)).toBe('1.25 MB')
  })

  it('formats binary MiB cleanly', () => {
    expect(formatMiB(0)).toBe('0 MiB')
    expect(formatMiB(1_048_576)).toBe('1 MiB')
    expect(formatMiB(bytesFor(1676602, 'fp32'))).toBe('6.396 MiB')
    expect(formatMiB(100)).toBe('< 0.001 MiB')
  })

  it('renders simple KaTeX strings as readable plain text without KaTeX', () => {
    expect(
      texToPlain('H_{\\text{out}} = \\left\\lfloor \\frac{128 + 2\\cdot 3 - 1\\cdot(7 - 1) - 1}{1} \\right\\rfloor + 1'),
    ).toBe('H_out = ⌊ (128 + 2· 3 - 1·(7 - 1) - 1) / (1) ⌋ + 1')
    expect(texToPlain('3 \\times 64 \\times 7^2 = 9\\,408')).toBe('3 × 64 × 7² = 9 408')
  })

  it('cleans LaTeX leaks: \\mathbb{1}, subscripts, relations and symbols', () => {
    expect(texToPlain('D = 1 + \\mathbb{1}_{bidirectional}')).toBe('D = 1 + 𝟙_bidirectional')
    expect(texToPlain('D = 1 + \\mathbb1_bidirectional')).toBe('D = 1 + 𝟙_bidirectional')
    expect(texToPlain('H_{out}')).toBe('H_out')
    expect(texToPlain('a \\approx b \\in \\mathcal{S}, 1,\\dots,n, \\lVert x \\rVert')).toBe('a ≈ b ∈ S, 1,…,n, ‖ x ‖')
  })

  it('joins formula parts without doubling relations', () => {
    expect(joinSteps(['(16, 10) →', '(16, 10)'])).toBe('(16, 10) → (16, 10)')
    expect(joinSteps(['a', 'b', 'c'])).toBe('a = b = c')
    expect(joinSteps(['x ≥', '3'])).toBe('x ≥ 3')
    expect(joinSteps(['x', '= 3'])).toBe('x = 3')
  })
})
