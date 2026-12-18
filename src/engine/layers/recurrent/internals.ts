import { type RecurrentSpec, cellGraph, total } from './cell-graph'
import type { Internals, UnrolledLayer } from '../../types'
import { owned, whole } from '../../internals'
import { n } from '../../tex'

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
