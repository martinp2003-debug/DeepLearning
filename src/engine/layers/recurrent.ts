/**
 * RNN / LSTM / GRU — multi-layer, bidirectional, PyTorch and Keras conventions.
 *
 * PyTorch (torch.nn.RNN / LSTM / GRU, batch_first): per layer l and direction,
 *   weight_ih_l{l}: (G·H, I_l)   weight_hh_l{l}: (G·H, H_out)
 *   bias_ih_l{l}, bias_hh_l{l}: (G·H) each  → TWO bias vectors
 *   LSTM with proj_size > 0: weight_hr_l{l}: (proj_size, H), and H_out = proj_size.
 *   I_0 = F, I_l = D·H_out for l ≥ 1.
 * Keras (SimpleRNN / LSTM / GRU, optionally wrapped in Bidirectional, stacked):
 *   kernel (I_l, G·H), recurrent_kernel (H, G·H), bias (G·H) → ONE bias vector,
 *   except GRU(reset_after=True) whose bias is (2, 3H) — same total as PyTorch.
 * Gates G: RNN 1, LSTM 4, GRU 3.
 * Cross-checked against real torch modules (see recurrent.test.ts).
 */
import { fmt, group, n, shapeTex } from '../tex'
import { recurrentInternals, type CellParams } from './recurrent-internals'
import {
  DimensionError,
  type ComputeContext,
  type ComputeResult,
  type ExplainSection,
  type ExplainStep,
  type LayerDef,
  type ParamDef,
  type ParamGroup,
  type ParamValue,
  type Shape,
} from '../types'

type Kind = 'RNN' | 'LSTM' | 'GRU'

const GATES: Record<Kind, number> = { RNN: 1, LSTM: 4, GRU: 3 }

function baseParams(kind: Kind): ParamDef[] {
  const common: ParamDef[] = [
    { key: 'hidden_size', label: 'hidden_size', kind: 'int', default: 128, min: 1, help: 'Hidden state size H' },
    { key: 'num_layers', label: 'num_layers', kind: 'int', default: 1, min: 1, help: 'Number of stacked layers' },
    { key: 'bidirectional', label: 'bidirectional', kind: 'bool', default: false },
    { key: 'bias', label: 'bias', kind: 'bool', default: true },
  ]
  const tail: ParamDef = {
    key: 'return_sequences',
    label: 'return_sequences',
    kind: 'bool',
    default: true,
    help: 'false: only the last time step is returned',
  }
  if (kind === 'RNN') {
    return [...common, { key: 'nonlinearity', label: 'nonlinearity', kind: 'enum', default: 'tanh', options: ['tanh', 'relu'] }, tail]
  }
  if (kind === 'LSTM') {
    return [
      ...common,
      { key: 'proj_size', label: 'proj_size', kind: 'int', default: 0, min: 0, help: 'Hidden state projection (PyTorch only)', visible: (_p, ctx) => ctx.framework === 'pytorch' },
      tail,
    ]
  }
  return [
    ...common,
    {
      key: 'reset_after',
      label: 'reset_after',
      kind: 'bool',
      default: true,
      help: 'Keras only: true → bias (2, 3H)',
      visible: (_p, ctx) => ctx.framework === 'keras',
    },
    tail,
  ]
}

function makeRecurrent(kind: Kind): LayerDef {
  const G = GATES[kind]
  return {
    type: kind,
    label: kind,
    category: 'recurrent',
    description: `${kind} — input (N, L, F), batch_first.`,
    params: baseParams(kind),
    compute(input: Shape, p: Record<string, ParamValue>, ctx: ComputeContext): ComputeResult {
      if (input.length !== 3) {
        throw new DimensionError(`${kind} expects a rank-3 tensor (N, L, F), got rank ${input.length} ${JSON.stringify(input)}`)
      }
      const [N, L, F] = input
      const H = p.hidden_size as number
      const layers = p.num_layers as number
      const bi = Boolean(p.bidirectional)
      const useBias = Boolean(p.bias)
      const retSeq = Boolean(p.return_sequences)
      const keras = ctx.framework === 'keras'
      const proj = kind === 'LSTM' ? ((p.proj_size as number | undefined) ?? 0) : 0
      const resetAfter = kind === 'GRU' ? Boolean(p.reset_after ?? true) : false
      const warnings: string[] = []

      if (proj > 0) {
        if (keras) throw new DimensionError('proj_size does not exist in Keras: set it to 0 or switch to PyTorch mode')
        if (proj >= H) throw new DimensionError(`proj_size (${proj}) must be strictly smaller than hidden_size (${H})`)
      }
      if (kind === 'GRU' && !keras && !resetAfter) {
        warnings.push('reset_after=false does not exist in PyTorch: PyTorch GRU always has two biases (b_ih and b_hh).')
      }

      const D = bi ? 2 : 1
      const Hout = proj || H
      const GH = G * H
      const output: Shape = retSeq ? [N, L, D * Hout] : [N, D * Hout]

      // Keras: GRU(reset_after=True) has a (2, 3H) bias; otherwise one bias vector.
      const kerasBiasShape = kind === 'GRU' && resetAfter ? [2, GH] : [GH]
      const biasCount = !useBias ? 0 : keras ? (kind === 'GRU' && resetAfter ? 2 * GH : GH) : 2 * GH

      const params: ParamGroup[] = []
      const layerSteps: ExplainStep[] = []
      let sum = 0
      const terms: string[] = []
      const dirNames = bi ? ['', '_reverse'] : ['']
      const kerasDir = bi ? ['forward', 'backward'] : ['']
      const cells: CellParams[][] = []

      for (let l = 0; l < layers; l++) {
        const I = l === 0 ? F : D * Hout
        cells.push([])
        for (let d = 0; d < D; d++) {
          let cell: CellParams
          if (!keras) {
            const sfx = `_l${l}${dirNames[d]}`
            cell = { wih: group(`weight_ih${sfx}`, 'weight', [GH, I]), whh: group(`weight_hh${sfx}`, 'weight', [GH, Hout]) }
            if (proj > 0) cell.whr = group(`weight_hr${sfx}`, 'weight', [proj, H])
            if (useBias) {
              cell.bih = group(`bias_ih${sfx}`, 'bias', [GH])
              cell.bhh = group(`bias_hh${sfx}`, 'bias', [GH])
            }
          } else {
            const prefix = layers === 1 && !bi ? '' : `layer${l}${bi ? '.' + kerasDir[d] : ''}.`
            cell = { wih: group(`${prefix}kernel`, 'weight', [I, GH]), whh: group(`${prefix}recurrent_kernel`, 'weight', [H, GH]) }
            if (useBias) cell.bias = group(`${prefix}bias`, 'bias', kerasBiasShape)
          }
          cells[l].push(cell)
          for (const g of [cell.wih, cell.whh, cell.whr, cell.bih, cell.bhh, cell.bias]) if (g) params.push(g)
          const wIh = GH * I
          const wHh = GH * Hout
          const wHr = proj > 0 ? proj * H : 0
          const total = wIh + wHh + wHr + biasCount
          sum += total
          terms.push(n(total))
        }
        const per = GH * I + GH * Hout + (proj > 0 ? proj * H : 0) + biasCount
        const projTex = proj > 0 ? ` + ${n(proj)} \\cdot ${n(H)}` : ''
        const projSub = proj > 0 ? ` + ${n(proj * H)}` : ''
        layerSteps.push({
          label: `Layer ${l} (I_${l} = ${fmt(I)}${l > 0 ? `, i.e. D·H_out = ${D}·${fmt(Hout)}` : ', i.e. F'}), per direction`,
          formula: `G\\,H\\,(I_${l} + H_{out})${projTex} + \\text{biases}`,
          substitution: `${G}\\cdot${n(H)}\\cdot(${n(I)} + ${n(Hout)})${projTex} + ${n(biasCount)} = ${n(GH * I)} + ${n(GH * Hout)}${projSub} + ${n(biasCount)}`,
          result: n(per),
        })
      }

      const biasFormula = keras
        ? kind === 'GRU' && resetAfter
          ? '2\\cdot 3H'
          : 'G\\,H'
        : '2\\,G\\,H'
      const biasStep: ExplainStep = {
        label: keras ? 'Bias (Keras)' : 'Bias (PyTorch: b_ih and b_hh)',
        formula: biasFormula,
        result: n(biasCount),
      }
      biasStep.substitution = useBias
        ? keras
          ? kind === 'GRU' && resetAfter
            ? `2\\cdot 3\\cdot ${n(H)}`
            : `${G}\\cdot ${n(H)}`
          : `2\\cdot ${G}\\cdot ${n(H)}`
        : '\\text{bias=False}'

      const dimSteps: ExplainStep[] = [
        {
          label: 'Output size per time step',
          formula: 'D\\cdot H_{out},\\quad D = 1 + \\mathbb{1}_{\\text{bidirectional}},\\ H_{out} = \\text{proj\\_size} \\text{ if } > 0 \\text{ else } H',
          substitution: `${D}\\cdot ${n(Hout)}`,
          result: n(D * Hout),
        },
        {
          label: 'Output',
          formula: retSeq ? '(N, L, D\\cdot H_{out})' : '(N, D\\cdot H_{out})\\ \\text{(last time step)}',
          result: shapeTex(output),
        },
      ]

      const totalStep: ExplainStep = {
        label: 'Total: sum over layers and directions',
        formula: '\\sum_{l=0}^{\\text{num\\_layers}-1}\\ \\sum_{d=1}^{D} \\left[ G\\,H\\,(I_l + H_{out}) + \\text{biases} \\right]',
        substitution: terms.length > 1 ? terms.join(' + ') : terms[0],
        result: n(sum),
      }

      const explain: ExplainSection[] = [
        { title: 'Dimensions', steps: dimSteps },
        {
          title: 'Parameters',
          steps: [
            {
              label: `Number of gates G (${kind})`,
              formula: 'G',
              result: String(G),
            },
            {
              label: 'General formula (one layer, one direction)',
              formula: 'G\\,H\\,(I + H_{out}) + \\text{biases}',
              substitution: `W_{ih} : G H \\cdot I,\\ \\ W_{hh} : G H \\cdot H_{out}${proj > 0 ? ',\\ \\ W_{hr} : \\text{proj\\_size}\\cdot H' : ''}`,
              result: `I_0 = F = ${n(F)},\\ \\ I_{l\\ge 1} = D\\cdot H_{out} = ${n(D * Hout)}`,
            },
            biasStep,
            ...layerSteps,
            totalStep,
          ],
        },
      ]
      const internals = recurrentInternals({
        cell: kind,
        keras,
        N,
        L,
        F,
        H,
        proj,
        D,
        numLayers: layers,
        nonlinearity: String(p.nonlinearity ?? 'tanh'),
        resetAfter,
        returnSequences: retSeq,
        output,
        cells,
      })
      return { output, params, explain, warnings: warnings.length ? warnings : undefined, internals }
    },
  }
}

export const recurrentLayers: LayerDef[] = [makeRecurrent('RNN'), makeRecurrent('LSTM'), makeRecurrent('GRU')]
