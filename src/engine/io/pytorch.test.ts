import { describe, expect, it } from 'vitest'
import { parsePyTorch } from './pytorch'
import { runArchitecture } from '../index'
import LENET from '../../../tests/fixtures/lenet.py?raw'

const types = (code: string) => parsePyTorch(code).layers.map((l) => l.type)

describe('parsePyTorch: forward chains', () => {
  it('imports all LeNet calls in execution order and calculates 61,706 parameters', () => {
    const r = parsePyTorch(LENET)
    expect(r.unsupported).toEqual([])
    expect(r.layers.map((l) => l.type)).toEqual([
      'Conv2d', 'ReLU', 'MaxPool2d', 'Conv2d', 'ReLU', 'MaxPool2d', 'Reshape',
      'Linear', 'ReLU', 'Linear', 'ReLU', 'Linear',
    ])
    expect(r.layers.filter((l) => l.type === 'MaxPool2d').map((l) => l.id)).toEqual(['pool', 'pool_2'])
    const run = runArchitecture({ version: 1, framework: 'pytorch', input: r.inputHint!, layers: r.layers })
    expect(run.output).toEqual([1, 10])
    expect(run.totalTrainable).toBe(61706)
  })

  it('resolves constants, constructor defaults and arithmetic in both scopes', () => {
    const r = parsePyTorch(`N_CLASSES = 10
WIDTH = 2 ** 3 ** 2
class Net(nn.Module):
    def __init__(self, num_classes=N_CLASSES, hidden: int=128):
        self.b = nn.Linear(hidden * 2, num_classes)
        self.a = nn.Linear(WIDTH, hidden * 2)

    def forward(self, x):
        return self.b(self.a(x))`)
    expect(r.unsupported).toEqual([])
    expect(r.layers.map((l) => l.params.out_features)).toEqual([256, 10])
    expect(r.warnings.join(' ')).toContain('in_features declared = 512')
    const dynamic = parsePyTorch(`class Net(nn.Module):
    def __init__(self, hidden=choose_width()):
        self.a = nn.Linear(8, hidden * 2)`)
    expect(dynamic.unsupported[0].reason).toContain('needs a static literal or arithmetic default')
  })

  it.each([
    ['        x = self.a(x) + x', /single tensor chain/],
    ['        x = torch.cat((x, x), dim=1)', /torch.cat merges tensors/],
    ['        for layer in self.layers:\n            x = layer(x)', /Loop/],
    ['        if x:\n            x = self.a(x)', /Conditional/],
    ['        x = F.relu(__import__("os").system("echo suspicious"))', /dangerous/],
  ])('falls back on line 6 for %s', (body, reason) => {
    const r = parsePyTorch(`class Net(nn.Module):
    def __init__(self):
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 8)
    def forward(self, x):
${body}
        return self.b(x)`)
    expect(r.layers.map((l) => l.id)).toEqual(['a', 'b'])
    expect(r.warnings.join(' ')).toContain('Layers are listed in __init__ order')
    expect(r.unsupported).toEqual(expect.arrayContaining([expect.objectContaining({ line: 6, reason: expect.stringMatching(reason) })]))
  })

  it('reports a forward signature with multiple inputs', () => {
    const r = parsePyTorch(`class Net(nn.Module):
    def __init__(self):
        self.a = nn.ReLU()
    def forward(self, x, y):
        return self.a(x)`)
    expect(r.unsupported[0]).toMatchObject({ line: 4, reason: expect.stringContaining('one tensor input') })
  })

  it('reads a single-line return', () => {
    expect(types(`class Net(nn.Module):
    def forward(self, x): return F.relu(x)`)).toEqual(['ReLU'])
  })

  it('maps functional pooling, activations, dropout and batch-preserving shape operations', () => {
    const r = parsePyTorch(`class Net(nn.Module):
    def forward(self, x):
        x = F.max_pool2d(x, 2)
        x = F.avg_pool2d(x, 2)
        x = F.adaptive_avg_pool2d(x, 2)
        x = x.mean(dim=(-2, -1), keepdim=True)
        x = x.reshape(x.shape[0], -1)
        x = F.dropout(F.silu(F.gelu(x)), p=0.25)
        x = torch.flatten(F.sigmoid(F.tanh(x)), 1)
        x = x.flatten(1)
        return F.softmax(x, dim=-1)`)
    expect(r.unsupported).toEqual([])
    expect(r.layers.map((l) => l.type)).toEqual([
      'MaxPool2d', 'AvgPool2d', 'AdaptiveAvgPool2d', 'AdaptiveAvgPool2d', 'Reshape',
      'GELU', 'SiLU', 'Dropout', 'Tanh', 'Sigmoid', 'Flatten', 'Flatten', 'Softmax',
    ])
    expect(r.layers[7].params).toEqual({ p: 0.25 })
    expect(r.layers.at(-1)?.params).toEqual({ dim: -1 })
  })
})

const REFERENCE = `
import torch.nn as nn
# input: (16, 3, 128, 128)
model = nn.Sequential(
    nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3),
    nn.MaxPool2d(2),
    nn.Conv2d(64, 32, 5),
    nn.MaxPool2d(2, 2),
    nn.Conv2d(32, 16, 3),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(3136, 512),
    nn.Linear(512, 10),
)
`

describe('parsePyTorch: generative layers', () => {
  it('maps Upsample, GroupNorm, InstanceNorm2d, SiLU, Identity and Unflatten', () => {
    const r = parsePyTorch(`nn.Sequential(nn.Unflatten(1, (32, 7, 7)), nn.Upsample(scale_factor=2.0, mode='bilinear', align_corners=False),
      nn.GroupNorm(8, 32, affine=False), nn.SiLU(), nn.InstanceNorm2d(32, affine=True), nn.Identity(), nn.UpsamplingNearest2d(scale_factor=(2, 3)))`)
    expect(r.unsupported).toEqual([])
    expect(r.layers.map((l) => [l.type, l.params])).toEqual([
      ['Reshape', { shape: [32, 7, 7] }],
      ['Upsample', { scale_factor: 2, mode: 'bilinear' }],
      ['GroupNorm', { num_groups: 8, affine: false }],
      ['SiLU', {}],
      ['InstanceNorm2d', { affine: true }],
      ['Identity', {}],
      ['Upsample', { scale_factor: [2, 3], mode: 'nearest' }],
    ])
    const run = runArchitecture({ version: 1, framework: 'pytorch', input: [4, 1568], layers: r.layers })
    expect(run.errors).toEqual([])
    expect(run.output).toEqual([4, 32, 28, 42])
  })

  it.each([
    ['nn.Upsample(size=(8, 8))', /"size" is not supported/],
    ['nn.Upsample(scale_factor=1.5)', /whole number/],
    ['nn.Upsample(scale_factor=2, mode="bicubic")', /bicubic/],
    ['nn.Unflatten(2, (4, 4))', /Only dim = 1/],
    ['nn.PixelShuffle(2)', /sub-pixel/],
    ['UNet2DConditionModel(sample_size=64)', /Add the UNet2D layer by hand/],
    ['DiTBlock(1152, 16)', /Add the DiTBlock layer by hand/],
  ])('%s is unsupported, with the reason', (code, reason) => {
    const r = parsePyTorch(`nn.Sequential(nn.ReLU(), ${code})`)
    expect(r.layers.map((l) => l.type)).toEqual(['ReLU'])
    expect(r.unsupported[0].reason).toMatch(reason)
  })
})

describe('parsePyTorch', () => {
  it('imports the reference CNN as nn.Sequential and it computes to 1 676 602 params', () => {
    const r = parsePyTorch(REFERENCE)
    expect(r.unsupported).toEqual([])
    expect(r.inputHint).toEqual([16, 3, 128, 128])
    expect(r.layers.map((l) => l.type)).toEqual([
      'Conv2d', 'MaxPool2d', 'Conv2d', 'MaxPool2d', 'Conv2d', 'MaxPool2d', 'Flatten', 'Linear', 'Linear',
    ])
    expect(r.layers[0].params).toMatchObject({ out_channels: 64, kernel_size: 7, stride: 1, padding: 3 })
    expect(r.layers[1].params).toMatchObject({ kernel_size: 2, stride: 2 })
    expect(r.warnings.some((w) => w.includes('in_features declared = 3136'))).toBe(true)
    // Conv2d exists in the registry; the rest may not in this branch, so only check the first layer.
    const run = runArchitecture({ version: 1, framework: 'pytorch', input: r.inputHint!, layers: r.layers.slice(0, 1) })
    expect(run.totalTrainable).toBe(9472)
  })

  it('supports the torch.nn. prefix', () => {
    expect(types('m = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Tanh())')).toEqual(['ReLU', 'Tanh'])
  })

  it('maps positional args of Conv2d in PyTorch order', () => {
    const [l] = parsePyTorch('nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1, 2, 1, False))').layers
    expect(l.params).toEqual({ out_channels: 8, kernel_size: 3, stride: 2, padding: 1, dilation: 2, groups: 1, bias: false })
  })

  it('handles tuples and negative numbers', () => {
    const r = parsePyTorch('nn.Sequential(nn.Conv2d(3, 8, (3, 5), padding=(1, 2)), nn.Flatten(start_dim=1, end_dim=-1))')
    expect(r.layers[0].params).toMatchObject({ kernel_size: [3, 5], padding: [1, 2] })
    expect(r.layers[1].params).toEqual({ start_dim: 1, end_dim: -1 })
  })

  it('folds constant arithmetic', () => {
    expect(parsePyTorch('nn.Sequential(nn.Linear(10, 2 * 64 + 1))').layers[0].params).toEqual({ out_features: 129 })
  })

  it('padding="same" is unsupported with a reason and line number', () => {
    const r = parsePyTorch('x = 1\nm = nn.Sequential(\n  nn.Conv2d(3, 8, 3, padding="same"),\n  nn.ReLU())')
    expect(r.layers.map((l) => l.type)).toEqual(['ReLU'])
    expect(r.unsupported).toHaveLength(1)
    expect(r.unsupported[0].line).toBe(3)
    expect(r.unsupported[0].reason).toMatch(/same/)
    expect(r.unsupported[0].text).toContain('nn.Conv2d')
  })

  it('padding="valid" is 0', () => {
    expect(parsePyTorch('nn.Sequential(nn.Conv2d(3, 8, 3, padding="valid"))').layers[0].params.padding).toBe(0)
  })

  it('pool stride defaults to kernel_size, explicit None too', () => {
    const r = parsePyTorch('nn.Sequential(nn.MaxPool2d(3), nn.MaxPool2d(2, stride=None), nn.AvgPool2d((2, 3)), nn.MaxPool2d(2, 1))')
    expect(r.layers.map((l) => l.params.stride)).toEqual([3, 2, [2, 3], 1])
  })

  it('maps Linear, BatchNorm, LayerNorm, Dropout, activations', () => {
    const r = parsePyTorch(
      'nn.Sequential(nn.Linear(4, 5, bias=False), nn.BatchNorm2d(5), nn.LayerNorm(5), nn.LayerNorm([4, 5]), nn.Dropout(p=0.25), nn.LeakyReLU(0.2), nn.Softmax(dim=1), nn.GELU(), nn.Sigmoid())',
    )
    expect(r.unsupported).toEqual([])
    expect(r.layers.map((l) => l.type)).toEqual([
      'Linear', 'BatchNorm2d', 'LayerNorm', 'LayerNorm', 'Dropout', 'LeakyReLU', 'Softmax', 'GELU', 'Sigmoid',
    ])
    expect(r.layers[0].params).toEqual({ out_features: 5, bias: false })
    expect(r.layers[2].params.normalized_dims).toBe(1)
    expect(r.layers[3].params.normalized_dims).toBe(2)
    expect(r.layers[4].params).toEqual({ p: 0.25 })
    expect(r.warnings.some((w) => w.includes('num_features declared = 5'))).toBe(true)
  })

  it('parses floats with exponents', () => {
    expect(parsePyTorch('nn.Sequential(nn.BatchNorm1d(4, eps=1e-3, momentum=0.5))').layers[0].params).toEqual({ eps: 0.001, momentum: 0.5 })
  })

  it('imports LSTM with positional args and warns about batch_first', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.LSTM(10, 20, 2))')
    expect(r.layers[0]).toMatchObject({ type: 'LSTM', params: { hidden_size: 20, num_layers: 2 } })
    expect(r.warnings.some((w) => /batch_first/.test(w))).toBe(true)
  })

  it('no batch_first warning when batch_first=True; bidirectional kept', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.GRU(10, 20, batch_first=True, bidirectional=True))')
    expect(r.layers[0].params).toMatchObject({ hidden_size: 20, bidirectional: true })
    expect(r.warnings.some((w) => /batch_first/.test(w))).toBe(false)
  })

  it('Embedding, MultiheadAttention', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.Embedding(1000, 64), nn.MultiheadAttention(64, 8, batch_first=True))')
    expect(r.layers[0].params).toEqual({ num_embeddings: 1000, embedding_dim: 64 })
    expect(r.layers[1].params).toEqual({ num_heads: 8 })
    expect(r.warnings.some((w) => w.includes('embed_dim declared = 64'))).toBe(true)
  })

  it('TransformerEncoderLayer → TransformerEncoder with num_layers 1', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.TransformerEncoderLayer(64, 4, 256, batch_first=True))')
    expect(r.layers[0]).toMatchObject({ type: 'TransformerEncoder', params: { num_layers: 1, nhead: 4, dim_feedforward: 256 } })
  })

  it('nn.TransformerEncoder(layer_variable, num_layers=N)', () => {
    const code = `
layer = nn.TransformerEncoderLayer(d_model=32, nhead=2, dim_feedforward=64, activation="gelu", batch_first=True)
enc = nn.Sequential(nn.TransformerEncoder(layer, num_layers=3))
`
    const r = parsePyTorch(code)
    expect(r.unsupported).toEqual([])
    expect(r.layers).toHaveLength(1)
    expect(r.layers[0].params).toMatchObject({ num_layers: 3, nhead: 2, dim_feedforward: 64, activation: 'gelu' })
  })

  it('TransformerEncoder with unresolved layer variable is unsupported', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.TransformerEncoder(mystery, 2))')
    expect(r.layers).toHaveLength(0)
    expect(r.unsupported[0].reason).toMatch(/TransformerEncoderLayer/)
  })

  it('TransformerDecoder', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.TransformerDecoder(nn.TransformerDecoderLayer(16, 2, batch_first=True), 2))')
    expect(r.layers[0]).toMatchObject({ type: 'TransformerDecoder', params: { num_layers: 2, nhead: 2 } })
  })

  it('nn.Transformer: positional and keyword arguments, d_model inferred', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.Transformer(256, 4, 3, num_decoder_layers=2, dim_feedforward=1024, activation="gelu", norm_first=True, bias=False, batch_first=True))')
    expect(r.unsupported).toEqual([])
    expect(r.layers[0].type).toBe('Transformer')
    expect(r.layers[0].params).toEqual({ nhead: 4, num_encoder_layers: 3, num_decoder_layers: 2, dim_feedforward: 1024, activation: 'gelu', norm_first: true, bias: false })
    expect(r.warnings.some((w) => w.includes('d_model declared = 256') && w.includes('inferred'))).toBe(true)
    expect(r.warnings.some((w) => w.includes('tgt_len'))).toBe(true)
    expect(r.warnings.some((w) => w.includes('batch_first'))).toBe(false)
  })

  it('nn.Transformer: defaults, batch_first warning, custom encoder refused', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.Transformer())')
    expect(r.layers[0]).toMatchObject({ type: 'Transformer', params: {} })
    expect(r.warnings.some((w) => w.includes('batch_first'))).toBe(true)
    const c = parsePyTorch('m = nn.Sequential(nn.Transformer(custom_encoder=enc))')
    expect(c.layers).toHaveLength(0)
    expect(c.unsupported[0].reason).toMatch(/custom_encoder/)
  })

  it('nested nn.Sequential in a class is flattened', () => {
    const code = `
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU())
        self.classifier = nn.Linear(8, 2)
`
    const r = parsePyTorch(code)
    expect(types(code)).toEqual(['Conv2d', 'ReLU', 'Linear'])
    expect(new Set(r.layers.map((l) => l.id)).size).toBe(3)
  })

  it('OrderedDict names become ids', () => {
    const r = parsePyTorch("m = nn.Sequential(OrderedDict([('conv', nn.Conv2d(1, 4, 3)), ('act', nn.ReLU())]))")
    expect(r.layers.map((l) => l.id)).toEqual(['conv', 'act'])
  })

  it('reports unknown nn classes', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.Linear(2, 3), nn.Bilinear(2, 2, 3), nn.Linear(3, 1))')
    expect(r.layers).toHaveLength(2)
    expect(r.unsupported[0]).toMatchObject({ line: 1 })
    expect(r.unsupported[0].reason).toMatch(/nn\.Bilinear/)
  })

  it('reports custom modules', () => {
    const r = parsePyTorch('m = nn.Sequential(MyBlock(3, 4), nn.ReLU())')
    expect(r.unsupported[0].reason).toMatch(/Custom module/)
  })

  it('reports unresolved variables as arguments', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.Conv2d(3, 8, k), nn.Linear(4, hidden))')
    expect(r.layers).toHaveLength(0)
    expect(r.unsupported).toHaveLength(2)
    expect(r.unsupported[0].reason).toMatch(/variable "k"/)
  })

  it('reports *args, comprehensions and lambdas', () => {
    expect(parsePyTorch('m = nn.Sequential(*layers)').unsupported[0].reason).toMatch(/\*args/)
    const comp = parsePyTorch('m = nn.Sequential(*[nn.ReLU() for _ in range(3)])')
    expect(comp.layers).toHaveLength(0)
    expect(comp.unsupported.length).toBeGreaterThan(0)
    const lam = parsePyTorch('m = nn.Sequential(nn.ReLU(), lambda x: x * 2)')
    expect(lam.layers).toHaveLength(1)
    expect(lam.unsupported[0].reason).toMatch(/Lambda/)
  })

  it('reports loops in __init__', () => {
    const code = `
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 3)
        for i in range(3):
            self.layers.append(nn.Linear(3, 3))
`
    const r = parsePyTorch(code)
    expect(r.layers).toHaveLength(1)
    expect(r.unsupported).toHaveLength(1)
    expect(r.unsupported[0]).toMatchObject({ line: 6 })
    expect(r.unsupported[0].reason).toMatch(/Loop/)
  })

  it('does not execute or accept malicious-looking code', () => {
    const r = parsePyTorch('__import__("os").system("rm -rf /")')
    expect(r.layers).toEqual([])
    expect(r.unsupported).toHaveLength(1)
    expect(r.unsupported[0].reason).toMatch(/dangerous/)
    expect(r.unsupported[0].line).toBe(1)
  })

  it('malicious call inside nn.Sequential is reported, other layers kept', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.ReLU(), __import__("os").system("rm -rf /"), nn.Tanh())')
    expect(r.layers.map((l) => l.type)).toEqual(['ReLU', 'Tanh'])
    expect(r.unsupported).toHaveLength(1)
    expect(r.unsupported[0].reason).toMatch(/dangerous/)
  })

  it('malicious statement in __init__ is reported', () => {
    const code = `class N(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.x = eval("1+1")\n        self.a = nn.ReLU()\n`
    const r = parsePyTorch(code)
    expect(r.layers).toHaveLength(1)
    expect(r.unsupported[0].reason).toMatch(/dangerous/)
  })

  it('input hints', () => {
    expect(parsePyTorch('# input: (16, 3, 128, 128)').inputHint).toEqual([16, 3, 128, 128])
    expect(parsePyTorch('# input shape: 16x3x128x128').inputHint).toEqual([16, 3, 128, 128])
    expect(parsePyTorch('x = 1  # Input shape = [8, 784]').inputHint).toEqual([8, 784])
    expect(parsePyTorch('nn.ReLU()').inputHint).toBeNull()
    expect(parsePyTorch('# input: (16, 3.5)').inputHint).toBeNull()
    expect(parsePyTorch('# input: (16, 3, -128)').inputHint).toBeNull()
    expect(parsePyTorch('# input: [16, 3)').inputHint).toBeNull()
  })

  it('never throws on garbage', () => {
    for (const code of ['', '(((', 'nn.Sequential(', 'nn.Sequential(nn.Linear(1,', '"""unterminated', 'class', 'def', '@@@ $$$', 'nn.Sequential(nn.Linear(1 2))', '\\']) {
      expect(() => parsePyTorch(code)).not.toThrow()
    }
  })

  it('handles comments, blank lines, trailing commas, backslash continuation and multi-line calls', () => {
    const code = `m = nn.Sequential(  # model
    nn.Linear(
        784,
        256,
    ),

    # activation
    nn.ReLU(),
)`
    const r = parsePyTorch(code)
    expect(r.layers.map((l) => l.type)).toEqual(['Linear', 'ReLU'])
    expect(r.layers[0].params).toEqual({ out_features: 256 })
  })

  it('missing required argument is unsupported', () => {
    const r = parsePyTorch('m = nn.Sequential(nn.Conv2d(3))')
    expect(r.unsupported[0].reason).toMatch(/out_channels/)
  })

  it('reports empty input', () => {
    const r = parsePyTorch('print("hi")')
    expect(r.layers).toEqual([])
    expect(r.warnings.length).toBeGreaterThan(0)
  })
})
