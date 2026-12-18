/**
 * Inside view of RNN / LSTM / GRU: one cell for one time step (one graph per stacked layer,
 * repeated × D directions), plus the "unrolled" metadata (layers × directions × time steps).
 *
 * Equations (PyTorch docs, gate order of the weight rows):
 *   RNN : h_t = act(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)
 *   LSTM: rows [i | f | g | o];  c_t = f ⊙ c_{t-1} + i ⊙ g;  h_t = o ⊙ tanh(c_t)  (· W_hr if proj_size)
 *   GRU : rows [r | z | n];  n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn));  h_t = (1 − z) ⊙ n + z ⊙ h_{t-1}
 * Keras: kernel W (I, G·H), recurrent_kernel U (H, G·H), one bias; GRU columns [z | r | h];
 *   GRU(reset_after=False) applies r before U_h: h̃ = tanh(x W_h + (r ⊙ h_{t-1}) U_h + b_h).
 */
import { n } from '../tex'
import { owned, slice, whole } from '../internals'
import type {
  InternalEdge,
  InternalGraph,
  InternalNode,
  InternalParam,
  Internals,
  ParamGroup,
  RecurrentCell,
  UnrolledLayer,
} from '../types'

/** The ParamGroups of one (layer, direction) cell, by role. */
export interface CellParams {
  /** PyTorch weight_ih / Keras kernel. */
  wih: ParamGroup
  /** PyTorch weight_hh / Keras recurrent_kernel. */
  whh: ParamGroup
  whr?: ParamGroup
  bih?: ParamGroup
  bhh?: ParamGroup
  /** Keras single bias (G·H) or (2, 3H) for GRU reset_after. */
  bias?: ParamGroup
}

export interface RecurrentSpec {
  cell: RecurrentCell
  keras: boolean
  N: number
  L: number
  F: number
  H: number
  proj: number
  D: 1 | 2
  numLayers: number
  nonlinearity: string
  resetAfter: boolean
  returnSequences: boolean
  output: number[]
  /** cells[l][d] */
  cells: CellParams[][]
}

const G = { RNN: 1, LSTM: 4, GRU: 3 } as const

const node = (
  id: string,
  label: string,
  kind: InternalNode['kind'],
  shapes: number[][],
  params: InternalParam[] = [],
  formula?: string,
  note?: string,
): InternalNode => ({ id, label, kind, shapes, params, formula, note })

const total = (ps: InternalParam[]) => ps.reduce((a, p) => a + p.count, 0)

function cellGraph(s: RecurrentSpec, l: number): InternalGraph {
  const { N, H, keras, cell } = s
  const Hout = s.proj || H
  const I = l === 0 ? s.F : s.D * Hout
  const GH = G[cell] * H
  const c = s.cells[l][0]
  const nodes: InternalNode[] = []
  const edges: InternalEdge[] = []
  const e = (from: string, to: string, kind?: InternalEdge['kind']) => edges.push(kind ? { from, to, kind } : { from, to })

  const inSym = l === 0 ? 'x_t' : `h_t^(${l - 1})`
  const inTex = l === 0 ? 'x_t' : `h_t^{(${l - 1})}`
  const xNote = l === 0 ? 'Input features at time step t.' : `Output of layer ${l - 1} at step t (D·H_out = ${s.D}·${Hout}).`
  nodes.push(node('x', inSym, 'input', [[N, I]], [], `${inTex} \\in \\mathbb{R}^{N \\times ${n(I)}}`, xNote))
  nodes.push(node('h_prev', 'h_{t-1}', 'state', [[N, Hout]], [], `h_{t-1} \\in \\mathbb{R}^{N \\times ${n(Hout)}}`, 'Hidden state from the previous time step (zeros at t = 1).'))
  e('x', 'ih')
  e('h_prev', 'hh', 'state')

  // Input and recurrent projections (all gates at once: G·H rows).
  const gl = cell === 'LSTM' ? 'i, f, g, o' : cell === 'GRU' ? (keras ? 'z, r, h' : 'r, z, n') : 'h'
  if (!keras) {
    nodes.push(node('ih', c.bih ? `W_ih·${inSym} + b_ih` : `W_ih·${inSym}`, 'linear', [[N, GH]], owned(whole(c.wih), c.bih && whole(c.bih)),
      `W_{ih}\\,${inTex}${c.bih ? ' + b_{ih}' : ''},\\quad W_{ih} \\in \\mathbb{R}^{${n(GH)} \\times ${n(I)}}`,
      `One matrix computes the input part of all ${G[cell]} gate${G[cell] > 1 ? 's' : ''} (${gl}) at once.`))
    nodes.push(node('hh', c.bhh ? 'W_hh·h_{t-1} + b_hh' : 'W_hh·h_{t-1}', 'linear', [[N, GH]], owned(whole(c.whh), c.bhh && whole(c.bhh)),
      `W_{hh}\\,h_{t-1}${c.bhh ? ' + b_{hh}' : ''},\\quad W_{hh} \\in \\mathbb{R}^{${n(GH)} \\times ${n(Hout)}}`,
      'The recurrent part: how the previous hidden state influences every gate.'))
  } else {
    const gruRA = cell === 'GRU' && s.resetAfter && c.bias
    nodes.push(node('ih', gruRA ? `${inSym}·W + b_in` : `${inSym}·W`, 'linear', [[N, GH]],
      owned(whole(c.wih), gruRA && slice(c.bias!, '[0]', [GH])),
      `${inTex}\\,W${gruRA ? ' + b_{in}' : ''},\\quad W \\in \\mathbb{R}^{${n(I)} \\times ${n(GH)}}\\ (\\text{kernel})`,
      `The kernel computes the input part of all ${G[cell]} gate${G[cell] > 1 ? 's' : ''} (${gl}) at once.`))
    if (cell === 'GRU' && !s.resetAfter) {
      nodes.push(node('hh', 'h_{t-1}·U_{z,r}', 'linear', [[N, 2 * H]], [slice(c.whh, `[:, 0:${2 * H}]`, [H, 2 * H])],
        `h_{t-1}\\,U_{z,r},\\quad U_{z,r} \\in \\mathbb{R}^{${n(H)} \\times ${n(2 * H)}}`,
        'reset_after=False: only the z and r columns of the recurrent kernel act on h_{t-1} directly.'))
    } else {
      nodes.push(node('hh', gruRA ? 'h_{t-1}·U + b_rec' : 'h_{t-1}·U', 'linear', [[N, GH]],
        owned(whole(c.whh), gruRA && slice(c.bias!, '[1]', [GH])),
        `h_{t-1}\\,U${gruRA ? ' + b_{rec}' : ''},\\quad U \\in \\mathbb{R}^{${n(H)} \\times ${n(GH)}}\\ (\\text{recurrent\\_kernel})`,
        'The recurrent kernel: how the previous hidden state influences every gate.'))
    }
  }

  const kerasBias = keras && c.bias && !(cell === 'GRU' && s.resetAfter) ? c.bias : undefined

  if (cell === 'RNN' || cell === 'LSTM') {
    nodes.push(node('sum', cell === 'LSTM' ? (kerasBias ? '+ b (all 4 gates)' : '+ (all 4 gates)') : kerasBias ? '+ b' : '+',
      'elementwise', [[N, GH]], owned(kerasBias && whole(kerasBias)),
      keras ? `z = ${inTex} W + h_{t-1} U${kerasBias ? ' + b' : ''}` : `z = W_{ih}${inTex}${c.bih ? ' + b_{ih}' : ''} + W_{hh}h_{t-1}${c.bhh ? ' + b_{hh}' : ''}`,
      keras ? 'Keras adds a single bias vector.' : 'PyTorch has two bias vectors (b_ih and b_hh); they are simply added.'))
    e('ih', 'sum')
    e('hh', 'sum')
  }

  if (cell === 'RNN') {
    const act = s.nonlinearity === 'relu' ? 'relu' : 'tanh'
    nodes.push(node('h_out', `h_t = ${act}(z)`, 'output', [[N, H]], [], `h_t = \\${act === 'relu' ? 'operatorname{relu}' : 'tanh'}(z)`, 'The new hidden state: goes to step t+1 and up to the next layer / the output.'))
    e('sum', 'h_out')
  } else if (cell === 'LSTM') {
    nodes.push(node('split', 'split into 4 gates', 'split', [[N, H], [N, H], [N, H], [N, H]], [],
      `z = [\\,z_i \\mid z_f \\mid z_g \\mid z_o\\,],\\ \\ z_\\ast \\in \\mathbb{R}^{N \\times ${n(H)}}`,
      `The ${n(GH)} columns are cut into 4 blocks of H = ${n(H)}.`))
    e('sum', 'split')
    const gates: [string, string, 'gate' | 'activation', string, string][] = [
      ['i', 'input gate σ', 'gate', 'i = \\sigma(z_i)', 'How much of the candidate to write (0…1).'],
      ['f', 'forget gate σ', 'gate', 'f = \\sigma(z_f)', 'How much of the old cell state to keep (0…1).'],
      ['g', 'candidate tanh', 'activation', 'g = \\tanh(z_g)', 'New content proposed for the cell state (−1…1).'],
      ['o', 'output gate σ', 'gate', 'o = \\sigma(z_o)', 'How much of the cell state to expose as h_t.'],
    ]
    for (const [id, label, kind, f, note] of gates) {
      nodes.push(node(id, label, kind, [[N, H]], [], f, note))
      e('split', id)
    }
    nodes.push(node('c_prev', 'c_{t-1}', 'state', [[N, H]], [], `c_{t-1} \\in \\mathbb{R}^{N \\times ${n(H)}}`, 'Cell state from the previous time step (zeros at t = 1).'))
    nodes.push(node('fc', 'f ⊙ c_{t-1}', 'elementwise', [[N, H]], [], 'f \\odot c_{t-1}', 'Element-wise product: forget part of the memory.'))
    nodes.push(node('ig', 'i ⊙ g', 'elementwise', [[N, H]], [], 'i \\odot g', 'Element-wise product: what gets written.'))
    nodes.push(node('c', '+ → c_t', 'elementwise', [[N, H]], [], 'c_t = f \\odot c_{t-1} + i \\odot g', 'The new cell state: the long-term memory.'))
    nodes.push(node('c_next', 'c_t → t+1', 'state', [[N, H]], [], 'c_t', 'Carried to step t+1 (never leaves the layer).'))
    nodes.push(node('h', s.proj ? 'o ⊙ tanh(c_t)' : 'h_t = o ⊙ tanh(c_t)', s.proj ? 'elementwise' : 'output', [[N, H]], [], `${s.proj ? '\\tilde h_t' : 'h_t'} = o \\odot \\tanh(c_t)`,
      s.proj ? 'tanh squashes c_t to (−1, 1); the output gate decides what to expose.' : 'tanh squashes c_t to (−1, 1); the output gate decides what to expose. Goes to step t+1 and up to the next layer / the output.'))
    e('f', 'fc'); e('c_prev', 'fc', 'state'); e('i', 'ig'); e('g', 'ig')
    e('fc', 'c'); e('ig', 'c'); e('c', 'h'); e('c', 'c_next', 'state'); e('o', 'h')
    if (s.proj && c.whr) {
      nodes.push(node('proj', 'h_t = W_hr·h̃ (proj)', 'linear', [[N, Hout]], [whole(c.whr)],
        `h_t = W_{hr}\\,\\tilde h_t,\\quad W_{hr} \\in \\mathbb{R}^{${n(s.proj)} \\times ${n(H)}}`,
        `proj_size: h_t is projected from H = ${n(H)} down to ${n(s.proj)}. Goes to step t+1 and up.`))
      e('h', 'proj')
    }
  } else {
    // GRU
    const ra = keras ? s.resetAfter : true
    const ord = keras ? { z: 0, r: 1, n: 2 } : { r: 0, z: 1, n: 2 }
    const nm = keras ? 'h' : 'n'
    const cols = (k: 'r' | 'z' | 'n') => `[:, ${ord[k] * H}:${(ord[k] + 1) * H}]`
    const bcol = (k: 'r' | 'z' | 'n') => `[${ord[k] * H}:${(ord[k] + 1) * H}]`
    nodes.push(node('split_i', 'split input part', 'split', [[N, H], [N, H], [N, H]], [],
      keras ? `${inTex} W = [\\,a_z \\mid a_r \\mid a_h\\,]` : `W_{ih}${inTex} + b_{ih} = [\\,a_r \\mid a_z \\mid a_n\\,]`, `Cut into 3 blocks of H = ${n(H)}.`))
    e('ih', 'split_i')
    if (ra) {
      nodes.push(node('split_h', 'split recurrent part', 'split', [[N, H], [N, H], [N, H]], [],
        keras ? 'h_{t-1} U + b_{rec} = [\\,u_z \\mid u_r \\mid u_h\\,]' : 'W_{hh}h_{t-1} + b_{hh} = [\\,u_r \\mid u_z \\mid u_n\\,]', `Cut into 3 blocks of H = ${n(H)}.`))
      e('hh', 'split_h')
    } else {
      nodes.push(node('split_h', 'split U_{z,r} part', 'split', [[N, H], [N, H]], [], 'h_{t-1} U_{z,r} = [\\,u_z \\mid u_r\\,]', `Cut into 2 blocks of H = ${n(H)}.`))
      e('hh', 'split_h')
    }
    const kb = (k: 'r' | 'z' | 'n') => (kerasBias ? [slice(kerasBias, bcol(k), [H])] : [])
    nodes.push(node('r', 'reset gate σ', 'gate', [[N, H]], kb('r'), `r = \\sigma(a_r + u_r${kerasBias ? ' + b_r' : ''})`, 'How much of h_{t-1} the candidate may use.'))
    nodes.push(node('z', 'update gate σ', 'gate', [[N, H]], kb('z'), `z = \\sigma(a_z + u_z${kerasBias ? ' + b_z' : ''})`, 'How much of the old state to keep.'))
    for (const g of ['r', 'z']) {
      e('split_i', g)
      e('split_h', g)
    }
    if (ra) {
      nodes.push(node('rn', `r ⊙ u_${nm}`, 'elementwise', [[N, H]], [], `r \\odot u_${nm}`,
        'reset_after: the reset gate scales the recurrent part after the matrix product.'))
      e('r', 'rn'); e('split_h', 'rn')
      nodes.push(node('n', 'candidate tanh', 'activation', [[N, H]], [], `${nm} = \\tanh(a_${nm} + r \\odot u_${nm})`, 'New content proposed for the hidden state.'))
      e('split_i', 'n'); e('rn', 'n')
    } else {
      nodes.push(node('rh', 'r ⊙ h_{t-1}', 'elementwise', [[N, H]], [], 'r \\odot h_{t-1}', 'reset_after=False: reset the state before the matrix product.'))
      e('r', 'rh'); e('h_prev', 'rh', 'state')
      nodes.push(node('hu', '(r⊙h_{t-1})·U_h', 'linear', [[N, H]], [slice(c.whh, cols('n'), [H, H])],
        `(r \\odot h_{t-1})\\,U_h,\\quad U_h \\in \\mathbb{R}^{${n(H)} \\times ${n(H)}}`, 'The last H columns of the recurrent kernel.'))
      e('rh', 'hu')
      nodes.push(node('n', 'candidate tanh', 'activation', [[N, H]], kb('n'), `\\tilde h = \\tanh(a_h + (r \\odot h_{t-1}) U_h${kerasBias ? ' + b_h' : ''})`, 'New content proposed for the hidden state.'))
      e('split_i', 'n'); e('hu', 'n')
    }
    nodes.push(node('h', 'h_t = (1−z)⊙n + z⊙h', 'output', [[N, H]], [], `h_t = (1 - z) \\odot ${ra ? nm : '\\tilde h'} + z \\odot h_{t-1}`,
      'Interpolate between the old state and the candidate. Goes to step t+1 and up to the next layer / the output.'))
    e('z', 'h'); e('n', 'h'); e('h_prev', 'h', 'state')
  }

  // Which equal parts the G·H tensors are made of, in the order of the weight rows (Keras: columns).
  if (cell !== 'RNN') {
    const gates = cell === 'LSTM' ? ['i', 'f', 'g', 'o'] : keras ? ['z', 'r', 'h'] : ['r', 'z', 'n']
    for (const x of nodes) {
      if (!['ih', 'hh', 'sum', 'split', 'split_i', 'split_h'].includes(x.id)) continue
      const recurrentOnly = x.id === 'hh' || x.id === 'split_h'
      x.gates = recurrentOnly && cell === 'GRU' && keras && !s.resetAfter ? ['z', 'r'] : gates
    }
  }

  const perDir = nodes.reduce((a, x) => a + total(x.params), 0)
  const single = s.numLayers === 1
  return {
    id: `layer${l}`,
    title: single ? `${cell} cell` : `Layer ${l}: ${cell} cell`,
    subtitle: `one time step t · I_${l} = ${l === 0 ? 'F' : 'D·H_out'} = ${I}`,
    nodes,
    edges,
    repeat: s.D,
    repeatLabel: s.D === 2 ? '× 2 directions (forward and backward, own weights)' : undefined,
    facts: [
      { label: 'Input size', tex: `I_${l} = ${l === 0 ? 'F' : 'D \\cdot H_{out}'} = ${l === 0 ? '' : `${s.D} \\cdot ${n(Hout)} = `}${n(I)}` },
      { label: 'Gate rows', tex: `G\\,H = ${G[cell]} \\cdot ${n(H)} = ${n(GH)}` },
      { label: 'Params per direction', tex: n(perDir) },
    ],
  }
}

export function recurrentInternals(s: RecurrentSpec): Internals {
  const Hout = s.proj || s.H
  const graphs = Array.from({ length: s.numLayers }, (_, l) => cellGraph(s, l))
  const layers: UnrolledLayer[] = graphs.map((_, l) => ({
    index: l,
    inputSize: l === 0 ? s.F : s.D * Hout,
    directions: s.cells[l].map((c, d) => {
      const params = owned(whole(c.wih), whole(c.whh), c.whr && whole(c.whr), c.bih && whole(c.bih), c.bhh && whole(c.bhh), c.bias && whole(c.bias))
      return { dir: d === 0 ? 'forward' : 'backward', params, total: total(params) }
    }),
  }))
  const bi = s.D === 2
  const outputFormula = s.returnSequences
    ? bi
      ? `y_t = [\\,\\overrightarrow{h}_t \\,;\\, \\overleftarrow{h}_t\\,] \\in \\mathbb{R}^{N \\times 2 \\cdot ${n(Hout)}},\\ \\ y \\in \\mathbb{R}^{${n(s.N)} \\times ${n(s.L)} \\times ${n(2 * Hout)}}`
      : `y_t = h_t^{(\\text{top})},\\ \\ y \\in \\mathbb{R}^{${n(s.N)} \\times ${n(s.L)} \\times ${n(Hout)}}`
    : bi
      ? `y = [\\,\\overrightarrow{h}_L \\,;\\, \\overleftarrow{h}_1\\,] \\in \\mathbb{R}^{${n(s.N)} \\times ${n(2 * Hout)}}`
      : `y = h_L^{(\\text{top})} \\in \\mathbb{R}^{${n(s.N)} \\times ${n(Hout)}}`
  const outputNote = s.returnSequences
    ? bi
      ? 'Every time step: the forward and backward hidden states of the top layer are concatenated (D·H_out).'
      : 'Every time step: the hidden state of the top layer.'
    : bi
      ? 'Last step only: each direction’s final state of the top layer, forward after step L and backward after step 1, concatenated (D·H_out).'
      : 'Last step only: the final hidden state of the top layer.'
  return {
    graphs,
    unrolled: {
      cell: s.cell,
      batch: s.N,
      seqLen: s.L,
      inputSize: s.F,
      hidden: s.H,
      hiddenOut: Hout,
      directions: s.D,
      numLayers: s.numLayers,
      cellState: s.cell === 'LSTM',
      returnSequences: s.returnSequences,
      output: s.output,
      layers,
      outputFormula,
      outputNote,
    },
  }
}
