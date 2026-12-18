"""Hand-written PyTorch references of generative blocks (no diffusers / timm needed).

Used by scripts/torch_ref.py. Module and attribute names follow the original code bases:
  - StyleGAN2:  NVlabs/stylegan2-ada-pytorch (SynthesisLayer, ToRGBLayer)
  - DiT:        facebookresearch/DiT (models.py)
  - U-Net:      diffusers UNet2DConditionModel, configuration of Stable Diffusion v1.5
  - ControlNet: diffusers ControlNetModel (lllyasviel/ControlNet)
Published totals these must reach: SD v1.5 U-Net 859 520 964; ControlNet 361 279 120;
DiT-XL/2 675 129 632 (trainable 674 834 720 + fixed position table 294 912).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- VAE / VQ-VAE ----------
class VAEBottleneck(nn.Module):
    def __init__(self, f, z):
        super().__init__()
        self.fc_mu, self.fc_logvar = nn.Linear(f, z), nn.Linear(f, z)

    def forward(self, x):
        mu, logvar = self.fc_mu(x), self.fc_logvar(x)
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)


class VectorQuantizer(nn.Module):
    def __init__(self, k, d):
        super().__init__()
        self.embedding = nn.Embedding(k, d)

    def forward(self, z):
        n, d, h, w = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, d)
        idx = torch.cdist(flat, self.embedding.weight).argmin(1)
        q = self.embedding(idx).view(n, h, w, d).permute(0, 3, 1, 2)
        return z + (q - z).detach()


# ---------- StyleGAN2 ----------
class ModulatedConv2d(nn.Module):
    def __init__(self, cin, cout, k=3, w_dim=512, demodulate=True, bias=True):
        super().__init__()
        self.affine = nn.Linear(w_dim, cin)
        self.weight = nn.Parameter(torch.randn(cout, cin, k, k))
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None
        self.w_dim, self.demodulate = w_dim, demodulate

    def conv(self, x, w):
        n, cin, h, wd = x.shape
        weight = self.weight[None] * self.affine(w).view(n, 1, cin, 1, 1)
        if self.demodulate:
            weight = weight / (weight.square().sum((2, 3, 4), keepdim=True) + 1e-8).sqrt()
        cout, k = weight.shape[1], weight.shape[-1]
        # One kernel per sample: fold the batch into the channels and use a grouped convolution.
        y = F.conv2d(x.reshape(1, n * cin, h, wd), weight.reshape(n * cout, cin, k, k), padding=k // 2, groups=n)
        return y.view(n, cout, h, wd)

    def forward(self, x):
        y = self.conv(x, torch.zeros(x.shape[0], self.w_dim, device=x.device))
        return y if self.bias is None else y + self.bias.view(1, -1, 1, 1)


class StyleBlock(ModulatedConv2d):
    def __init__(self, cin, cout, k=3, w_dim=512, noise=True):
        super().__init__(cin, cout, k, w_dim)
        self.noise_strength = nn.Parameter(torch.zeros([])) if noise else None

    def forward(self, x):
        y = self.conv(x, torch.zeros(x.shape[0], self.w_dim, device=x.device))
        if self.noise_strength is not None:
            y = y + self.noise_strength * torch.randn(y.shape[0], 1, *y.shape[2:], device=y.device)
        return F.leaky_relu(y + self.bias.view(1, -1, 1, 1), 0.2)


# ---------- DiT ----------
class PatchEmbed(nn.Module):
    def __init__(self, p, c, e):
        super().__init__()
        self.proj = nn.Conv2d(c, e, p, p)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


def sinusoid(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * f[None]
    return torch.cat([a.cos(), a.sin()], -1)


class DiTConditioning(nn.Module):
    """t_embedder + y_embedder; computes c but returns the tokens, as in the app's chain."""

    def __init__(self, e, classes=1000, null_class=True, freq=256):
        super().__init__()
        self.freq = freq
        self.mlp = nn.Sequential(nn.Linear(freq, e), nn.SiLU(), nn.Linear(e, e))
        self.table = nn.Embedding(classes + null_class, e) if classes else None

    def forward(self, x):
        t = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        c = self.mlp(sinusoid(t, self.freq))
        if self.table is not None:
            c = c + self.table(t)
        assert c.shape == (x.shape[0], x.shape[2])
        return x


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    def __init__(self, e, h, ratio=4.0):
        super().__init__()
        hidden = int(e * ratio)
        self.h = h
        self.norm1 = nn.LayerNorm(e, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(e, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(e, 3 * e), nn.Linear(e, e)
        self.fc1, self.fc2 = nn.Linear(e, hidden), nn.Linear(hidden, e)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(e, 6 * e))

    def attn(self, x):
        n, t, e = x.shape
        q, k, v = self.qkv(x).reshape(n, t, 3, self.h, e // self.h).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, e))

    def forward(self, x, c=None):
        c = torch.zeros(x.shape[0], x.shape[2], device=x.device) if c is None else c
        b1, g1, a1, b2, g2, a2 = self.ada(c).chunk(6, 1)
        x = x + a1[:, None] * self.attn(modulate(self.norm1(x), b1, g1))
        return x + a2[:, None] * self.fc2(F.gelu(self.fc1(modulate(self.norm2(x), b2, g2)), approximate="tanh"))


class DiTFinalLayer(nn.Module):
    def __init__(self, e, p, out, grid):
        super().__init__()
        self.norm = nn.LayerNorm(e, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(e, 2 * e))
        self.linear = nn.Linear(e, p * p * out)
        self.p, self.out, self.grid = p, out, grid

    def forward(self, x):
        shift, scale = self.ada(torch.zeros(x.shape[0], x.shape[2], device=x.device)).chunk(2, 1)
        x = self.linear(modulate(self.norm(x), shift, scale))
        (h, w), p = self.grid, self.p
        x = x.reshape(x.shape[0], h, w, p, p, self.out)
        return torch.einsum("nhwpqc->nchpwq", x).reshape(x.shape[0], self.out, h * p, w * p)


# ---------- U-Net (diffusers UNet2DConditionModel) ----------
class Resnet(nn.Module):
    def __init__(self, cin, cout, temb, g):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(g, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.time_emb_proj = nn.Linear(temb, cout)
        self.norm2, self.conv2 = nn.GroupNorm(g, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x))) + self.time_emb_proj(F.silu(t))[:, :, None, None]
        return self.conv_shortcut(x) + self.conv2(F.silu(self.norm2(h)))


class Attention(nn.Module):
    def __init__(self, c, ctx, h):
        super().__init__()
        self.h = h
        self.to_q, self.to_k, self.to_v = (nn.Linear(d, c, bias=False) for d in (c, ctx, ctx))
        self.to_out = nn.Linear(c, c)

    def forward(self, x, ctx):
        split = lambda y: y.reshape(y.shape[0], y.shape[1], self.h, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(self.to_q(x)), split(self.to_k(ctx)), split(self.to_v(ctx)))
        return self.to_out(y.transpose(1, 2).reshape(x.shape))


class SpatialTransformer(nn.Module):
    def __init__(self, c, ctx, h, g):
        super().__init__()
        self.norm, self.proj_in, self.proj_out = nn.GroupNorm(g, c), nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.norm1, self.attn1 = nn.LayerNorm(c), Attention(c, c, h)
        self.norm2, self.attn2 = (nn.LayerNorm(c), Attention(c, ctx, h)) if ctx else (None, None)
        self.norm3 = nn.LayerNorm(c)
        self.geglu, self.ff_out = nn.Linear(c, 8 * c), nn.Linear(4 * c, c)

    def forward(self, x, ctx):
        n, c, h, w = x.shape
        y = self.proj_in(self.norm(x)).flatten(2).transpose(1, 2)
        z = self.norm1(y)
        y = y + self.attn1(z, z)
        if self.attn2 is not None:
            y = y + self.attn2(self.norm2(y), ctx)
        a, gate = self.geglu(self.norm3(y)).chunk(2, -1)
        y = y + self.ff_out(a * F.gelu(gate))
        return x + self.proj_out(y.transpose(1, 2).reshape(n, c, h, w))


class Level(nn.Module):
    """One resolution level: resnets, optional transformers, optional down/up sampling."""

    def __init__(self, ins, c, temb, ctx, h, g, attn, resample=None):
        super().__init__()
        self.resnets = nn.ModuleList(Resnet(i, c, temb, g) for i in ins)
        self.attns = nn.ModuleList(SpatialTransformer(c, ctx, h, g) for _ in ins) if attn else None
        self.resample = {"down": lambda: nn.Conv2d(c, c, 3, 2, 1), "up": lambda: nn.Conv2d(c, c, 3, padding=1),
                         None: nn.Identity}[resample]()
        self.kind = resample

    def step(self, i, x, t, ctx):
        x = self.resnets[i](x, t)
        return self.attns[i](x, ctx) if self.attns else x


class Encoder(nn.Module):
    """conv_in, time embedding, down path, mid block: the part that ControlNet copies."""

    def __init__(self, cin, chans, layers, attn, ctx, h, g):
        super().__init__()
        self.ctx_dim, self.c0 = ctx, chans[0]
        temb = 4 * chans[0]
        self.time = nn.Sequential(nn.Linear(chans[0], temb), nn.SiLU(), nn.Linear(temb, temb))
        self.conv_in = nn.Conv2d(cin, chans[0], 3, padding=1)
        self.down, self.skips, prev = nn.ModuleList(), [chans[0]], chans[0]
        for i, c in enumerate(chans):
            last = i == len(chans) - 1
            self.down.append(Level([prev] + [c] * (layers - 1), c, temb, ctx, h, g, attn[i], None if last else "down"))
            self.skips += [c] * (layers + (not last))
            prev = c
        self.mid1, self.mid2 = Resnet(prev, prev, temb, g), Resnet(prev, prev, temb, g)
        self.mid_attn = SpatialTransformer(prev, ctx, h, g)

    def context(self, x):
        t = self.time(sinusoid(torch.zeros(x.shape[0], dtype=torch.long, device=x.device), self.c0))
        return t, torch.zeros(x.shape[0], 77, self.ctx_dim, device=x.device) if self.ctx_dim else None

    def encode(self, x, hint=None):
        t, ctx = self.context(x)
        x = self.conv_in(x)
        x = x if hint is None else x + hint
        skips = [x]
        for lv in self.down:
            for i in range(len(lv.resnets)):
                x = lv.step(i, x, t, ctx)
                skips.append(x)
            if lv.kind:
                x = lv.resample(x)
                skips.append(x)
        return skips, self.mid2(self.mid_attn(self.mid1(x, t), ctx), t), t, ctx


class UNet(Encoder):
    def __init__(self, cin, chans, layers=2, attn=(1, 1, 1, 0), ctx=768, h=8, g=32):
        super().__init__(cin, chans, layers, attn, ctx, h, g)
        self.up, skips, prev, temb = nn.ModuleList(), list(self.skips), chans[-1], 4 * chans[0]
        for j, c in enumerate(reversed(chans)):
            ins = []
            for _ in range(layers + 1):
                ins.append(prev + skips.pop())
                prev = c
            last = j == len(chans) - 1
            self.up.append(Level(ins, c, temb, ctx, h, g, attn[len(chans) - 1 - j], None if last else "up"))
        self.norm_out, self.conv_out = nn.GroupNorm(g, chans[0]), nn.Conv2d(chans[0], cin, 3, padding=1)

    def forward(self, x, extra=None):
        skips, x, t, ctx = self.encode(x)
        if extra is not None:
            skips, x = [s + e for s, e in zip(skips, extra[0], strict=True)], x + extra[1]
        for lv in self.up:
            for i in range(len(lv.resnets)):
                x = lv.step(i, torch.cat([x, skips.pop()], 1), t, ctx)
            if lv.kind:
                x = lv.resample(F.interpolate(x, scale_factor=2.0, mode="nearest"))
        return self.conv_out(F.silu(self.norm_out(x)))


class ControlNet(nn.Module):
    """Locked U-Net + trainable encoder copy + hint encoder + zero convolutions."""

    def __init__(self, cin, chans, hint=3, hint_chans=(16, 32, 96, 256), **kw):
        super().__init__()
        self.unet = UNet(cin, chans, **kw).requires_grad_(False)
        kw = dict(layers=2, attn=(1, 1, 1, 0), ctx=768, h=8, g=32) | kw
        self.copy = Encoder(cin, chans, **kw)
        convs, prev = [nn.Conv2d(hint, hint_chans[0], 3, padding=1)], hint_chans[0]
        for c in hint_chans[1:]:
            convs += [nn.Conv2d(prev, prev, 3, padding=1), nn.Conv2d(prev, c, 3, 2, 1)]
            prev = c
        self.hint = nn.ModuleList([*convs, nn.Conv2d(prev, chans[0], 3, padding=1)])
        self.zero = nn.ModuleList(nn.Conv2d(c, c, 1) for c in self.copy.skips)
        self.zero_mid = nn.Conv2d(chans[-1], chans[-1], 1)
        self.hint_in, self.f = hint, 2 ** (len(hint_chans) - 1)

    def forward(self, x):
        h = torch.zeros(x.shape[0], self.hint_in, x.shape[2] * self.f, x.shape[3] * self.f, device=x.device)
        for i, conv in enumerate(self.hint):
            h = conv(h) if i == len(self.hint) - 1 else F.silu(conv(h))
        skips, mid, _, _ = self.copy.encode(x, h)
        return self.unet(x, ([z(s) for z, s in zip(self.zero, skips, strict=True)], self.zero_mid(mid)))
