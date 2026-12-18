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
  const xNote = l === 0 ? 'What the cell reads at this time step, for example one word or one sensor reading.' : `The output of layer ${l - 1} at the same time step. It has ${s.D} · ${Hout} features: one hidden state per direction.`
  nodes.push(node('x', inSym, 'input', [[N, I]], [], `${inTex} \\in \\mathbb{R}^{N \\times ${n(I)}}`, xNote))
  nodes.push(node('h_prev', 'h_{t-1}', 'state', [[N, Hout]], [], `h_{t-1} \\in \\mathbb{R}^{N \\times ${n(Hout)}}`, 'The hidden state: a summary of everything the cell has read so far. It comes from the previous time step and starts at 0.'))
  e('x', 'ih')
  e('h_prev', 'hh', 'state')

  // Input and recurrent projections (all gates at once: G·H rows).
  const gl = cell === 'LSTM' ? 'i, f, g, o' : cell === 'GRU' ? (keras ? 'z, r, h' : 'r, z, n') : 'h'
  if (!keras) {
    nodes.push(node('ih', c.bih ? `W_ih·${inSym} + b_ih` : `W_ih·${inSym}`, 'linear', [[N, GH]], owned(whole(c.wih), c.bih && whole(c.bih)),
      `W_{ih}\\,${inTex}${c.bih ? ' + b_{ih}' : ''},\\quad W_{ih} \\in \\mathbb{R}^{${n(GH)} \\times ${n(I)}}`,
      (cell === 'RNN' ? 'Computes how the current input influences the new hidden state.' : `Computes how the current input influences each of the ${G[cell]} internal vectors (${gl}). One large matrix does it in a single product, which is faster than ${G[cell]} small ones.`)))
    nodes.push(node('hh', c.bhh ? 'W_hh·h_{t-1} + b_hh' : 'W_hh·h_{t-1}', 'linear', [[N, GH]], owned(whole(c.whh), c.bhh && whole(c.bhh)),
      `W_{hh}\\,h_{t-1}${c.bhh ? ' + b_{hh}' : ''},\\quad W_{hh} \\in \\mathbb{R}^{${n(GH)} \\times ${n(Hout)}}`,
      (cell === 'RNN' ? 'Computes how the past, stored in the hidden state, influences the new hidden state.' : `Computes how the past, stored in the hidden state, influences each of the ${G[cell]} internal vectors.`)))
  } else {
    const gruRA = cell === 'GRU' && s.resetAfter && c.bias
    nodes.push(node('ih', gruRA ? `${inSym}·W + b_in` : `${inSym}·W`, 'linear', [[N, GH]],
      owned(whole(c.wih), gruRA && slice(c.bias!, '[0]', [GH])),
      `${inTex}\\,W${gruRA ? ' + b_{in}' : ''},\\quad W \\in \\mathbb{R}^{${n(I)} \\times ${n(GH)}}\\ (\\text{kernel})`,
      (cell === 'RNN' ? 'Computes how the current input influences the new hidden state. Keras calls this matrix the kernel.' : `Computes how the current input influences each of the ${G[cell]} internal vectors (${gl}). Keras calls this matrix the kernel.`)))
    if (cell === 'GRU' && !s.resetAfter) {
      nodes.push(node('hh', 'h_{t-1}·U_{z,r}', 'linear', [[N, 2 * H]], [slice(c.whh, `[:, 0:${2 * H}]`, [H, 2 * H])],
        `h_{t-1}\\,U_{z,r},\\quad U_{z,r} \\in \\mathbb{R}^{${n(H)} \\times ${n(2 * H)}}`,
        'Computes how the past influences the two gates z and r. The candidate is computed later, because with reset_after = False the reset gate must act on h_{t-1} first.'))
    } else {
      nodes.push(node('hh', gruRA ? 'h_{t-1}·U + b_rec' : 'h_{t-1}·U', 'linear', [[N, GH]],
        owned(whole(c.whh), gruRA && slice(c.bias!, '[1]', [GH])),
        `h_{t-1}\\,U${gruRA ? ' + b_{rec}' : ''},\\quad U \\in \\mathbb{R}^{${n(H)} \\times ${n(GH)}}\\ (\\text{recurrent\\_kernel})`,
        'Computes how the past, stored in the hidden state, influences the new values. Keras calls this matrix the recurrent kernel.'))
    }
  }

  const kerasBias = keras && c.bias && !(cell === 'GRU' && s.resetAfter) ? c.bias : undefined

  if (cell === 'RNN' || cell === 'LSTM') {
    nodes.push(node('sum', cell === 'LSTM' ? (kerasBias ? '+ b (3 gates, candidate)' : '+ (3 gates, candidate)') : kerasBias ? '+ b' : '+',
      'elementwise', [[N, GH]], owned(kerasBias && whole(kerasBias)),
      keras ? `z = ${inTex} W + h_{t-1} U${kerasBias ? ' + b' : ''}` : `z = W_{ih}${inTex}${c.bih ? ' + b_{ih}' : ''} + W_{hh}h_{t-1}${c.bhh ? ' + b_{hh}' : ''}`,
      keras ? 'Adds the contribution of the input, that of the past, and one bias vector.' : 'Adds the contribution of the input and that of the past. Each already contains its own bias (b_ih and b_hh), which is why PyTorch counts one more bias vector than Keras.'))
    e('ih', 'sum')
    e('hh', 'sum')
  }

  if (cell === 'RNN') {
    const act = s.nonlinearity === 'relu' ? 'relu' : 'tanh'
    nodes.push(node('h_out', `h_t = ${act}(z)`, 'output', [[N, H]], [], `h_t = \\${act === 'relu' ? 'operatorname{relu}' : 'tanh'}(z)`, 'The new hidden state, squeezed by the activation. It is both the output of this step and the memory passed to step t + 1.'))
    e('sum', 'h_out')
  } else if (cell === 'LSTM') {
    nodes.push(node('split', 'split into 4 parts', 'split', [[N, H], [N, H], [N, H], [N, H]], [],
      `z = [\\,z_i \\mid z_f \\mid z_g \\mid z_o\\,],\\ \\ z_\\ast \\in \\mathbb{R}^{N \\times ${n(H)}}`,
      `The ${GH} columns are cut into 4 vectors of H = ${H} values: three gates (i, f, o) and one candidate (g).`))
    e('sum', 'split')
    const gates: [string, string, 'gate' | 'activation', string, string][] = [
      ['i', 'input gate σ', 'gate', 'i = \\sigma(z_i)', 'The input gate: how much of the new content to write into the memory, from 0 (nothing) to 1 (everything), for each of the H values.'],
      ['f', 'forget gate σ', 'gate', 'f = \\sigma(z_f)', 'The forget gate: how much of the old memory to keep, from 0 (erase) to 1 (keep), for each of the H values.'],
      ['g', 'candidate tanh', 'activation', 'g = \\tanh(z_g)', 'The candidate: new content, between −1 and 1, that could be written into the memory. It is not a gate, so it uses tanh instead of a sigmoid.'],
      ['o', 'output gate σ', 'gate', 'o = \\sigma(z_o)', 'The output gate: how much of the memory to show to the next layer at this step, from 0 to 1.'],
    ]
    for (const [id, label, kind, f, note] of gates) {
      nodes.push(node(id, label, kind, [[N, H]], [], f, note))
      e('split', id)
    }
    nodes.push(node('c_prev', 'c_{t-1}', 'state', [[N, H]], [], `c_{t-1} \\in \\mathbb{R}^{N \\times ${n(H)}}`, 'The cell state: the long-term memory of the LSTM, passed from step to step. It starts at 0.'))
    nodes.push(node('fc', 'f ⊙ c_{t-1}', 'elementwise', [[N, H]], [], 'f \\odot c_{t-1}', 'Multiplies each value of the old memory by its forget gate. Values close to 0 are erased.'))
    nodes.push(node('ig', 'i ⊙ g', 'elementwise', [[N, H]], [], 'i \\odot g', 'Multiplies the candidate by the input gate: only the selected part will be written.'))
    nodes.push(node('c', '+ → c_t', 'elementwise', [[N, H]], [], 'c_t = f \\odot c_{t-1} + i \\odot g', 'The new memory: what was kept from the old one plus what is written now. Because it is a sum, gradients survive over many time steps, which a plain RNN cannot achieve.'))
    nodes.push(node('c_next', 'c_t → t+1', 'state', [[N, H]], [], 'c_t', 'The memory is passed to step t + 1. Unlike h_t, it is not given to the next layer.'))
    nodes.push(node('h', s.proj ? 'o ⊙ tanh(c_t)' : 'h_t = o ⊙ tanh(c_t)', s.proj ? 'elementwise' : 'output', [[N, H]], [], `${s.proj ? '\\tilde h_t' : 'h_t'} = o \\odot \\tanh(c_t)`,
      s.proj ? 'The memory is squeezed between −1 and 1, then the output gate selects what to show.' : 'The new hidden state: the memory is squeezed between −1 and 1, then the output gate selects what to show. It is the output of this step and also goes to step t + 1.'))
    e('f', 'fc'); e('c_prev', 'fc', 'state'); e('i', 'ig'); e('g', 'ig')
    e('fc', 'c'); e('ig', 'c'); e('c', 'h'); e('c', 'c_next', 'state'); e('o', 'h')
    if (s.proj && c.whr) {
      nodes.push(node('proj', 'h_t = W_hr·h̃ (proj)', 'linear', [[N, Hout]], [whole(c.whr)],
        `h_t = W_{hr}\\,\\tilde h_t,\\quad W_{hr} \\in \\mathbb{R}^{${n(s.proj)} \\times ${n(H)}}`,
        `Because proj_size is set, the hidden state is reduced from ${H} to ${s.proj} values. The recurrent matrix becomes smaller, so the layer has fewer parameters.`))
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
      keras ? `${inTex} W = [\\,a_z \\mid a_r \\mid a_h\\,]` : `W_{ih}${inTex} + b_{ih} = [\\,a_r \\mid a_z \\mid a_n\\,]`, `The contribution of the input is cut into 3 vectors of H = ${H} values: two gates (r, z) and one candidate.`))
    e('ih', 'split_i')
    if (ra) {
      nodes.push(node('split_h', 'split recurrent part', 'split', [[N, H], [N, H], [N, H]], [],
        keras ? 'h_{t-1} U + b_{rec} = [\\,u_z \\mid u_r \\mid u_h\\,]' : 'W_{hh}h_{t-1} + b_{hh} = [\\,u_r \\mid u_z \\mid u_n\\,]', `The contribution of the past is cut in the same way: two gates (r, z) and one candidate, H = ${H} values each.`))
      e('hh', 'split_h')
    } else {
      nodes.push(node('split_h', 'split U_{z,r} part', 'split', [[N, H], [N, H]], [], 'h_{t-1} U_{z,r} = [\\,u_z \\mid u_r\\,]', `The contribution of the past to the two gates z and r is cut into 2 vectors of H = ${H} values.`))
      e('hh', 'split_h')
    }
    const kb = (k: 'r' | 'z' | 'n') => (kerasBias ? [slice(kerasBias, bcol(k), [H])] : [])
    nodes.push(node('r', 'reset gate σ', 'gate', [[N, H]], kb('r'), `r = \\sigma(a_r + u_r${kerasBias ? ' + b_r' : ''})`, 'The reset gate: how much of the past the candidate may use, from 0 (ignore it) to 1 (use all of it).'))
    nodes.push(node('z', 'update gate σ', 'gate', [[N, H]], kb('z'), `z = \\sigma(a_z + u_z${kerasBias ? ' + b_z' : ''})`, 'The update gate: how much of the old hidden state to keep, from 0 (replace it) to 1 (keep it). It does the work of the input and forget gates of an LSTM.'))
    for (const g of ['r', 'z']) {
      e('split_i', g)
      e('split_h', g)
    }
    if (ra) {
      nodes.push(node('rn', `r ⊙ u_${nm}`, 'elementwise', [[N, H]], [], `r \\odot u_${nm}`,
        'Multiplies the contribution of the past by the reset gate, so the candidate can ignore part of the history.'))
      e('r', 'rn'); e('split_h', 'rn')
      nodes.push(node('n', 'candidate tanh', 'activation', [[N, H]], [], `${nm} = \\tanh(a_${nm} + r \\odot u_${nm})`, 'The candidate: a proposed new hidden state, between −1 and 1, computed from the input and the allowed part of the past.'))
      e('split_i', 'n'); e('rn', 'n')
    } else {
      nodes.push(node('rh', 'r ⊙ h_{t-1}', 'elementwise', [[N, H]], [], 'r \\odot h_{t-1}', 'Multiplies the old hidden state by the reset gate before the matrix product (reset_after = False), so the candidate can ignore part of the history.'))
      e('r', 'rh'); e('h_prev', 'rh', 'state')
      nodes.push(node('hu', '(r⊙h_{t-1})·U_h', 'linear', [[N, H]], [slice(c.whh, cols('n'), [H, H])],
        `(r \\odot h_{t-1})\\,U_h,\\quad U_h \\in \\mathbb{R}^{${n(H)} \\times ${n(H)}}`, 'Computes how the allowed part of the past influences the candidate. It uses the last H columns of the recurrent kernel.'))
      e('rh', 'hu')
      nodes.push(node('n', 'candidate tanh', 'activation', [[N, H]], kb('n'), `\\tilde h = \\tanh(a_h + (r \\odot h_{t-1}) U_h${kerasBias ? ' + b_h' : ''})`, 'The candidate: a proposed new hidden state, between −1 and 1, computed from the input and the allowed part of the past.'))
      e('split_i', 'n'); e('hu', 'n')
    }
    nodes.push(node('h', 'h_t = (1−z)⊙n + z⊙h', 'output', [[N, H]], [], `h_t = (1 - z) \\odot ${ra ? nm : '\\tilde h'} + z \\odot h_{t-1}`,
      'The new hidden state: a blend of the old one (weight z) and the candidate (weight 1 − z). It is the output of this step and also goes to step t + 1.'))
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
    subtitle: `${cell === 'LSTM' ? 'An LSTM reads a sequence one step at a time and keeps two memories: a short-term state h and a long-term state c. Three gates decide what to erase, what to write and what to show.' : cell === 'GRU' ? 'A GRU reads a sequence one step at a time and keeps one memory, the hidden state h. Two gates decide how much of the past to use and how much to replace, with fewer parameters than an LSTM.' : 'An RNN reads a sequence one step at a time. At each step it combines the input with its hidden state h, a summary of the past. It is simple, but it forgets long sequences quickly.'} The diagram shows one time step t, and the same weights are used at every step.`,
    nodes,
    edges,
    repeat: s.D,
    repeatLabel: s.D === 2 ? '× 2 directions (forward and backward, own weights)' : undefined,
    facts: [
      { label: 'Input size', tex: `I_${l} = ${l === 0 ? 'F' : 'D \\cdot H_{out}'} = ${l === 0 ? '' : `${s.D} \\cdot ${n(Hout)} = `}${n(I)}`, note: l === 0 ? 'The number of features F of the input sequence.' : 'This layer reads the layer below: one hidden state of size H_out for each of its D directions.' },
      { label: 'Rows of the weight matrices', tex: `G\\,H = ${G[cell]} \\cdot ${n(H)} = ${n(GH)}`, note: cell === 'LSTM' ? 'G = 4 vectors of size H: three gates and one candidate.' : cell === 'GRU' ? 'G = 3 vectors of size H: two gates and one candidate.' : 'G = 1: an RNN only computes its new hidden state.' },
      { label: 'Parameters per direction', tex: n(perDir), note: 'They do not depend on the sequence length, because every time step uses the same weights.' },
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
      ? 'The output contains one vector per time step. Each one joins the forward and backward hidden states of the top layer, so every position knows what comes before and after it.'
      : 'The output contains one vector per time step: the hidden state of the top layer.'
    : bi
      ? 'Only the final states are returned, as a summary of the whole sequence. The forward direction ends at step L and the backward one at step 1; the two vectors are joined.'
      : 'Only the final hidden state of the top layer is returned, as a summary of the whole sequence.'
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
