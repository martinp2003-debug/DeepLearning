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

export type { CellParams, RecurrentSpec } from './recurrent/cell-graph'
export { recurrentInternals } from './recurrent/internals'
