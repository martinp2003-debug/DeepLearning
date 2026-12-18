/**
 * Every expected number below was cross-checked against real torch modules
 * (nn.LSTM / nn.GRU / nn.RNN, PyTorch 2.x, `sum(p.numel())` and `named_parameters()`).
 * Keras numbers follow the Keras docs formula: kernel (I, G·H) + recurrent_kernel (H, G·H) + bias
 * (G·H, or (2, 3H) for GRU reset_after=True).
 */
import { describe, expect, it } from 'vitest'
import { runArchitecture } from '../index'
import type { Architecture, Framework } from '../types'

const run = (type: string, params: Record<string, unknown>, framework: Framework = 'pytorch', input = [8, 5, 10]) =>
  runArchitecture({
    version: 1,
    framework,
    input,
    layers: [{ id: 'a', type, params: params as never }],
  } as Architecture)

describe('LSTM', () => {
  it('F=10, H=20: PyTorch 2560 vs Keras 2480', () => {
    const pt = run('LSTM', { hidden_size: 20 })
    const kr = run('LSTM', { hidden_size: 20 }, 'keras')
    expect(pt.totalTrainable).toBe(2560) // torch: nn.LSTM(10,20)
    expect(kr.totalTrainable).toBe(2480)
    expect(pt.output).toEqual([8, 5, 20])
    expect(pt.layers[0].params.map((g) => g.name)).toEqual(['weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0'])
    expect(pt.layers[0].params[0].shape).toEqual([80, 10])
    expect(kr.layers[0].params.map((g) => g.name)).toEqual(['kernel', 'recurrent_kernel', 'bias'])
    expect(kr.layers[0].params[0].shape).toEqual([10, 80])
  })

  it('2-layer bidirectional: layer-1 input is 2H, total 15040 (torch)', () => {
    const r = run('LSTM', { hidden_size: 20, num_layers: 2, bidirectional: true })
    expect(r.totalTrainable).toBe(15040)
    expect(r.output).toEqual([8, 5, 40])
    const byName = Object.fromEntries(r.layers[0].params.map((g) => [g.name, g.shape]))
    expect(byName['weight_ih_l0']).toEqual([80, 10])
    expect(byName['weight_ih_l1']).toEqual([80, 40])
    expect(byName['weight_ih_l1_reverse']).toEqual([80, 40])
    expect(byName['weight_hh_l0_reverse']).toEqual([80, 20])
  })

  it('Keras bidirectional stack uses the same input sizes', () => {
    const r = run('LSTM', { hidden_size: 20, num_layers: 2, bidirectional: true }, 'keras')
    // torch total 15040 minus one bias vector (80) per (layer, direction) = 4 * 80
    expect(r.totalTrainable).toBe(15040 - 4 * 80)
    expect(r.layers[0].params.some((g) => g.name === 'layer1.backward.kernel' && g.shape[0] === 40)).toBe(true)
  })

  it('proj_size: 1460 (torch nn.LSTM(10,20,proj_size=5)) and 2-layer bi 5840', () => {
    const r = run('LSTM', { hidden_size: 20, proj_size: 5 })
    expect(r.totalTrainable).toBe(1460)
    expect(r.output).toEqual([8, 5, 5])
    expect(r.layers[0].params.find((g) => g.name === 'weight_hr_l0')?.shape).toEqual([5, 20])
    const r2 = run('LSTM', { hidden_size: 20, proj_size: 5, num_layers: 2, bidirectional: true })
    expect(r2.totalTrainable).toBe(5840)
    expect(r2.output).toEqual([8, 5, 10])
  })

  it('explanation: symbolic proj_size term, no chained "=" across unrelated expressions', () => {
    const r = run('LSTM', { hidden_size: 20, proj_size: 5, num_layers: 2 })
    const steps = r.layers[0].explain.flatMap((s) => s.steps)
    const tex = steps.map((s) => [s.formula, s.substitution].filter(Boolean).join(' '))
    expect(steps.find((s) => s.label.startsWith('General'))!.formula).toContain('H_{out}\\,H')
    expect(steps.find((s) => s.label.startsWith('Total'))!.formula).toContain('H_{out}\\,H')
    expect(steps.find((s) => s.label.startsWith('Layer 0'))!.formula).toContain('H_{out}\\,H')
    // formula / substitution never contain a "=" of their own, except the explicit I_l definition
    expect(tex.filter((t) => t.replace(/\\sum_\{[^}]*\}/g, '').includes('=') && !t.startsWith('I_{l'))).toEqual([])
  })
  it('proj_size is rejected in Keras mode and when >= hidden_size', () => {
    expect(run('LSTM', { hidden_size: 20, proj_size: 5 }, 'keras').layers[0].error).toMatch(/proj_size/)
    expect(run('LSTM', { hidden_size: 20, proj_size: 20 }).layers[0].error).toMatch(/proj_size/)
  })

  it('return_sequences=false drops the time axis', () => {
    expect(run('LSTM', { hidden_size: 20, return_sequences: false }).output).toEqual([8, 20])
    expect(run('LSTM', { hidden_size: 20, return_sequences: false, bidirectional: true }).output).toEqual([8, 40])
  })

  it('bias=false removes biases', () => {
    expect(run('LSTM', { hidden_size: 20, bias: false }).totalTrainable).toBe(2400)
  })

  it('explanations show formula, per-layer sizes and the sum', () => {
    const e = run('LSTM', { hidden_size: 20, num_layers: 2, bidirectional: true }).layers[0].explain
    expect(e.map((s) => s.title)).toEqual(['Dimensions', 'Parameters'])
    const text = JSON.stringify(e[1])
    expect(text).toContain('G\\\\,H\\\\,(I')
    expect(text).toContain('15\\\\,040')
  })
})

describe('GRU', () => {
  it('PyTorch GRU(10,20) = 1920 (torch)', () => {
    expect(run('GRU', { hidden_size: 20 }).totalTrainable).toBe(1920)
  })

  it('Keras reset_after true vs false', () => {
    const t = run('GRU', { hidden_size: 20, reset_after: true }, 'keras')
    const f = run('GRU', { hidden_size: 20, reset_after: false }, 'keras')
    expect(t.totalTrainable).toBe(1920) // 3·20·30 + 2·60
    expect(f.totalTrainable).toBe(1860) // 3·20·30 + 60
    expect(t.layers[0].params.find((g) => g.name === 'bias')?.shape).toEqual([2, 60])
    expect(f.layers[0].params.find((g) => g.name === 'bias')?.shape).toEqual([60])
  })

  it('2-layer bidirectional GRU = 11280 (torch)', () => {
    expect(run('GRU', { hidden_size: 20, num_layers: 2, bidirectional: true }).totalTrainable).toBe(11280)
  })

  it('reset_after=false in PyTorch mode warns but counts two biases', () => {
    const r = run('GRU', { hidden_size: 20, reset_after: false })
    expect(r.totalTrainable).toBe(1920)
    expect(r.layers[0].warnings.length).toBe(1)
  })
})

describe('RNN', () => {
  it('RNN(10,20) = 640, no bias 600, 3-layer bi 6240 (torch)', () => {
    expect(run('RNN', { hidden_size: 20 }).totalTrainable).toBe(640)
    expect(run('RNN', { hidden_size: 20, bias: false }).totalTrainable).toBe(600)
    expect(run('RNN', { hidden_size: 20, num_layers: 3, bidirectional: true }).totalTrainable).toBe(6240)
    expect(run('RNN', { hidden_size: 20 }, 'keras').totalTrainable).toBe(620)
  })
})

describe('input validation', () => {
  it('requires rank 3', () => {
    for (const t of ['RNN', 'LSTM', 'GRU']) {
      const r = run(t, {}, 'pytorch', [8, 10])
      expect(r.ok).toBe(false)
      expect(r.layers[0].error).toMatch(/rank-3/)
    }
  })
})
