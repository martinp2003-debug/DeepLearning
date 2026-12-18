/** Map recurrent, embedding, attention, and Transformer constructors to engine parameters. */

import type { ParamValue } from '../../types'
import { checkDeclaredInputs, fmtExpr, put, Unsup, type Args, type BuildCtx, type Spec } from './arguments'

function rnnSpec(type: 'RNN' | 'LSTM' | 'GRU'): Spec {
  const sig =
    type === 'RNN'
      ? ['input_size', 'hidden_size', 'num_layers', 'nonlinearity', 'bias', 'batch_first', 'dropout', 'bidirectional']
      : type === 'LSTM'
        ? ['input_size', 'hidden_size', 'num_layers', 'bias', 'batch_first', 'dropout', 'bidirectional', 'proj_size']
        : ['input_size', 'hidden_size', 'num_layers', 'bias', 'batch_first', 'dropout', 'bidirectional']
  return {
    type,
    sig,
    declared: [{ argument: 'input_size', axis: -1 }],
    ignore: ['dropout'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = {}
      p.hidden_size = a.int('hidden_size', true)!
      put(p, 'num_layers', a.int('num_layers'))
      put(p, 'bidirectional', a.bool('bidirectional'))
      put(p, 'bias', a.bool('bias'))
      if (type === 'LSTM') put(p, 'proj_size', a.int('proj_size'))
      if (type === 'RNN') {
        const nl = a.str('nonlinearity')
        if (nl !== undefined && nl !== 'tanh' && nl !== 'relu') throw new Unsup(`Unknown nonlinearity "${nl}".`)
        put(p, 'nonlinearity', nl)
      }
      if (a.bool('batch_first') !== true)
        ctx.warn('batch_first is not True: the app assumes batch_first=True, input (N, L, F).')
      return p
    },
  }
}

function activationParam(a: Args): ParamValue | undefined {
  const e = a.raw('activation')
  if (e === undefined) return undefined
  const name = e.k === 'str' ? e.v : e.k === 'name' ? e.name.split('.').pop()! : null
  if (name === 'relu' || name === 'gelu') return name
  throw new Unsup(`Unsupported activation ${fmtExpr(e)} (only "relu" and "gelu").`)
}

function encoderLayerParams(a: Args, ctx: BuildCtx, decoder: boolean): Record<string, ParamValue> {
  const p: Record<string, ParamValue> = { num_layers: 1 }
  p.nhead = a.int('nhead', true)!
  put(p, 'dim_feedforward', a.int('dim_feedforward'))
  put(p, 'dropout', a.float('dropout'))
  put(p, 'activation', activationParam(a))
  put(p, 'norm_first', a.bool('norm_first'))
  put(p, 'bias', a.bool('bias'))
  if (a.bool('batch_first') !== true) ctx.warn('batch_first is not True: the app assumes batch_first=True, input (N, L, E).')
  if (decoder) ctx.warn('Decoder cross-attention memory is assumed to have the same dimension E as the input.')
  return p
}

function transformerLayerSpec(decoder: boolean): Spec {
  return {
    type: decoder ? 'TransformerDecoder' : 'TransformerEncoder',
    sig: ['d_model', 'nhead', 'dim_feedforward', 'dropout', 'activation', 'layer_norm_eps', 'batch_first', 'norm_first', 'bias'],
    declared: [{ argument: 'd_model', axis: -1 }],
    ignore: ['layer_norm_eps'],
    build: (a, ctx) => encoderLayerParams(a, ctx, decoder),
  }
}

function transformerStackSpec(decoder: boolean): Spec {
  const layerCls = decoder ? 'TransformerDecoderLayer' : 'TransformerEncoderLayer'
  return {
    type: decoder ? 'TransformerDecoder' : 'TransformerEncoder',
    sig: decoder ? [`${decoder ? 'decoder' : 'encoder'}_layer`, 'num_layers', 'norm'] : ['encoder_layer', 'num_layers', 'norm', 'enable_nested_tensor', 'mask_check'],
    ignore: ['enable_nested_tensor', 'mask_check'],
    build(a, ctx) {
      const inner = ctx.resolveLayer(a.raw(decoder ? 'decoder_layer' : 'encoder_layer'), layerCls)
      const spec = transformerLayerSpec(decoder)
      const bound = inner.args
      const p = spec.build(bound, inner.ctx)
      p.num_layers = a.int('num_layers', true)!
      if (a.raw('norm') !== undefined && a.raw('norm')!.k !== 'none') ctx.warn('The final `norm` module is ignored.')
      checkDeclaredInputs(bound, spec, inner.ctx)
      return p
    },
  }
}

export const SEQUENCE_SPECS: Record<string, Spec> = {
  RNN: rnnSpec('RNN'),
  LSTM: rnnSpec('LSTM'),
  GRU: rnnSpec('GRU'),
  Embedding: {
    type: 'Embedding',
    sig: ['num_embeddings', 'embedding_dim', 'padding_idx', 'max_norm', 'norm_type', 'scale_grad_by_freq', 'sparse', '_weight', '_freeze', 'device', 'dtype'],
    ignore: ['padding_idx', 'max_norm', 'norm_type', 'scale_grad_by_freq', 'sparse'],
    build(a, ctx) {
      const weight = a.raw('_weight')
      if (weight && weight.k !== 'none') ctx.warn('Custom _weight is not modelled.')
      const p: Record<string, ParamValue> = {
        num_embeddings: a.int('num_embeddings', true)!, embedding_dim: a.int('embedding_dim', true)!,
      }
      put(p, 'freeze', a.bool('_freeze'))
      return p
    },
  },
  MultiheadAttention: {
    type: 'MultiheadAttention',
    sig: ['embed_dim', 'num_heads', 'dropout', 'bias', 'add_bias_kv', 'add_zero_attn', 'kdim', 'vdim', 'batch_first'],
    declared: [{ argument: 'embed_dim', axis: -1 }],
    ignore: ['dropout'],
    build(a, ctx) {
      const p: Record<string, ParamValue> = { num_heads: a.int('num_heads', true)! }
      put(p, 'bias', a.bool('bias'))
      if (a.bool('batch_first') !== true) ctx.warn('batch_first is not True: the app assumes batch_first=True, input (N, L, E).')
      if (a.bool('add_bias_kv') || a.bool('add_zero_attn') || a.has('kdim') || a.has('vdim'))
        ctx.warn('add_bias_kv / add_zero_attn / kdim / vdim are not modelled.')
      return p
    },
  },
  TransformerEncoderLayer: transformerLayerSpec(false),
  TransformerDecoderLayer: transformerLayerSpec(true),
  TransformerEncoder: transformerStackSpec(false),
  TransformerDecoder: transformerStackSpec(true),
  Transformer: {
    type: 'Transformer',
    sig: [
      'd_model', 'nhead', 'num_encoder_layers', 'num_decoder_layers', 'dim_feedforward', 'dropout', 'activation',
      'custom_encoder', 'custom_decoder', 'layer_norm_eps', 'batch_first', 'norm_first', 'bias',
    ],
    declared: [{ argument: 'd_model', axis: -1, optional: true }],
    ignore: ['layer_norm_eps'],
    build(a, ctx) {
      for (const k of ['custom_encoder', 'custom_decoder']) {
        const e = a.raw(k)
        if (e !== undefined && e.k !== 'none') throw new Unsup(`Argument "${k}" is not supported.`)
      }
      const p: Record<string, ParamValue> = {}
      if (!a.has('d_model')) ctx.checkInput('d_model', -1, 512)
      for (const k of ['nhead', 'num_encoder_layers', 'num_decoder_layers', 'dim_feedforward']) put(p, k, a.int(k))
      put(p, 'dropout', a.float('dropout'))
      put(p, 'activation', activationParam(a))
      put(p, 'norm_first', a.bool('norm_first'))
      put(p, 'bias', a.bool('bias'))
      if (a.bool('batch_first') !== true) ctx.warn('batch_first is not True: the app assumes batch_first=True, input (N, S, E).')
      ctx.warn('the target length is not in the constructor: tgt_len = 0 means T = S. Set tgt_len if your target sequence has another length.')
      return p
    },
  },
}
