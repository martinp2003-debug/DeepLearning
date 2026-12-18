# NN Dims independent review

Reviewed baseline `ada3922` on the review branch. The checked counts agree with the independent derivations below. The largest user-facing issue was the amount of explanation shown before a student asked for it.

## Findings by severity

| Severity | Area | Finding and disposition |
| --- | --- | --- |
| High | Correctness | The PyTorch import shape field treated negative and fractional dimensions as delimiters. A student could import different dimensions from the ones entered. Shape entry now requires positive, safe integers, and shape comments reject incomplete and malformed lists. JSON dimensions must also be safe integers. |
| High | Reliability | Legal JSON layer IDs containing quotes broke CSS selector construction when jumping to a failed layer. The app now uses literal row IDs for those jumps and escapes the selectors used for focus. |
| High | UX clutter | Presets displayed every description and training objective in the menu. It now shows grouped names, with one compact preview on hover or focus. |
| Medium | Correctness | Bias-free attention and feed-forward formulas displayed bias terms despite correct totals. The U-Net explanation could claim an attention map at a resolution with no attention and omitted the time projection bias. A noise-disabled StyleBlock explanation omitted the output activation. Fixed with focused formula and shape assertions. |
| Medium | UX clutter | The main screen exposed precision, two memory estimates, four secondary columns and advisory messages by default. These now live in Memory, More columns and expanded layer notes. |
| Medium | Code | The network 3D tab threw on renderer creation without WebGL. It now offers the table, and Inside still falls back to 2D. Both paths are covered by the same browser regression. |
| Medium | Performance | KaTeX and its CSS were eager dependencies. The production entry fell from 969.17 kB to 705.87 kB minified and from 303.22 kB to 225.47 kB gzip. KaTeX is first requested when math is displayed. The build still warns about the entry and the shared Three.js chunk exceeding 500 kB. |
| Low | Tests | Existing formula tests could pass with a correct result and incorrect symbolic math. Existing warning assertions also accepted unrequested default content. The new checks cover symbolic formulas, focus-driven preset previews, hidden details, memory units, malformed imports and failure navigation. |

## Browser audit

Used the separate Chrome DevTools MCP instance at 1280×800 and 1920×1080 in light and dark. Screenshots are in `/tmp/nn-dims-codex/` as `before-` and `after-` files by viewport, theme and screen. The `contact-` files index the after views. The verification script and live engine results are `verify.py` and `engine-probes.json` in the same directory. The main screenshots include the first-visit hint.

| Screen | Default content removed or moved |
| --- | --- |
| Main | Removed the duplicate layer count from the summary, the live input element count, the input legend and the results toolbar instructions. Dimension labels retain contextual help. Layer actions appear on hover or focus. The first-visit guide is one dismissible sentence. Blocking errors and stale results remain visible. |
| Table and expanded row | The table opens with layer, input, output and trainable count. More columns shows weight, bias, cumulative and activation figures. Opening a row shows the shape and parameter math. Framework comparison, advisory notes, model-specific sections and parameter tensors expand on request. |
| Network 3D | Removed the permanent toolbar instructions. The reset control carries navigation help and a selected composite offers the Inside action. |
| Inside, 2D and 3D | Reviewed LSTM cell and unrolled modes, Transformer encoder and full, VAE, U-Net, DiT and ControlNet. Subtitles, attention callouts, layer totals beyond the header, legend and general prose moved into Diagram details. Nodes still expose their math and tensors when inspected. |
| Import and shortcuts | Shortened the JSON and PyTorch introductions, removed repeated shortcut prose, and collapsed the post-import skipped lines behind their count. A shape error stays visible when it blocks import. |

The most crowded remaining views are the U-Net and ControlNet diagrams at 1280×800. The wiring still depicts the full graph. Reworking those layouts or changing which edges the visualization shows would be a separate design decision.

## Independent calculation results

Built small torch.nn modules and forwarded tensors with local PyTorch 2.15.0. Used its meta device for nn.Transformer and the DiT component parameter inventory. For SD and ControlNet, independently summed the convolution, norm, attention, conditioning and residual-block terms from the channel schedule and compared them with the live engine. No fixture was used as the independent oracle.

| Probe | Output shape | Count |
| --- | --- | ---: |
| Grouped/dilated Conv2d | (2, 6, 6, 6) | 186 |
| Grouped ConvTranspose2d with output padding | (2, 6, 10, 14) | 114 |
| MaxPool1d and AvgPool1d with ceil mode and a dropped final window | (2, 4, 4) | 0 |
| Two-layer bidirectional LSTM, F=10 and H=20 | (2, 7, 40) | PyTorch 15,040 · Keras 14,720 |
| Two-layer bidirectional GRU, same sizes | (2, 7, 40) | PyTorch and Keras reset-after 11,280 · Keras reset-before 11,040 |
| MultiheadAttention, E=32 and 4 heads | (2, 7, 32) | 4,224 |
| Default nn.Transformer, source length 7 and target length 5 | (2, 5, 512) | 44,140,544 |
| DCGAN generator and discriminator | (16, 3, 64, 64) / (16, 1, 1, 1) | 3,576,704 / 2,765,568 trainable |
| DiT-S/2 and DiT-XL/2 | (2, 8, 32, 32) | 32,865,056 / 674,834,720 trainable |
| SD v1.5 U-Net | (1, 4, 64, 64) | 859,520,964 trainable |
| SD v1.5 ControlNet with locked U-Net | (1, 4, 64, 64) | 361,279,120 trainable + 859,520,964 frozen |

For the recurrent check, each direction uses G·H·(I+H) weights, where I is 10 in the first layer and 40 in the second. Each bias vector contributes G·H. I derived the Keras figures from the bias conventions and checked the GRU rule against the Keras reference. I did not run TensorFlow. [Keras GRU reference](https://keras.io/api/layers/recurrent_layers/gru/)

DiT adds 256·E frozen positional values to the trainable totals, giving 32,963,360 and 675,129,632. These round to the published 33M and 675M. The presets now describe the substituted 1D encoding and excluded table. VQ-VAE and the StyleGAN2 block are explicitly marked simplified. [DiT paper](https://arxiv.org/abs/2212.09748)

The U-Net sum was 11,840 stem + 2,050,560 time + 249,612,480 down + 97,038,080 mid + 510,795,840 up + 12,164 output. ControlNet adds 348,712,960 copied encoder parameters, 1,086,480 in the condition encoder and 11,479,680 in zero convolutions. I checked the v1.5 U-Net configuration and derived ControlNet from the stated companion architecture. I did not load either published checkpoint. [SD v1.5 U-Net configuration](https://huggingface.co/diffusers/stable-diffusion-variants/blob/main/unet/config.json)

Memory uses 8/4/2/2/1 bytes for FP64/FP32/FP16/BF16/INT8. For example, 1,048,576 FP32 elements are 4,194,304 bytes, 4.194304 MB or 4 MiB. The inference estimate includes frozen weights, buffers, and the sum of input and layer outputs. The training estimate adds gradients, optimizer states and optional master weights. It uses layer outputs as a proxy for autograd storage. See [the memory model](./ARCHITECTURE.md#memory-model).

## Code verification and remaining scope

- The engine imports no React, Three.js or DOM APIs. The PyTorch reader tokenizes and inspects expressions without evaluation. An unknown function between supported layers was reported and the neighbors imported. The existing adversarial input tests also passed.
- The keyboard tests cover clearing a numeric field, editing mid-string without moving the caret, preserving previous results until Calculate and reporting errors without stealing focus. Preset load, import, reset and clear are existing whole-network actions that also commit a result. Their behavior was retained.
- Stage schedules frames on demand and cleans up scene geometry, materials, texture maps, listeners, resize observer and renderer on teardown. Production Chrome recorded five created and five lost WebGL contexts over three network-tab cycles and two Inside 3D cycles, with zero canvases remaining. A live resize changed the network canvas from 1460×888 to 896×608 while retaining all ten labels.
- Remaining scope includes dynamic `forward()` graphs, tied trainable weights, exact arithmetic above JavaScript's safe integer range, and hardware-level peak memory.

The follow-up work added static forward chains, training memory, grouped U-Net skips and a collapsed ControlNet overview, and results tables that fit at 1024 px. The supported import and memory contracts are in [Architecture](./ARCHITECTURE.md). The diagram and results behavior is in [UI](./ui.md).

## Commits and validation

- `b534e55` fixes the engine explanations and import validation.
- `34b6daa` defers KaTeX and its CSS until the first formula.
- `2a920ab` applies progressive disclosure, makes 3D renderer failure recoverable and updates the browser tests.

Passed `pnpm tsc -b`, `pnpm vitest run` (911 tests), `pnpm vite build`, and `PW_PORT=5193 pnpm exec playwright test` (34 tests). The project does not define a separate lint command. The production cold-load check confirmed neither KaTeX nor Three.js was requested until its view was used.

### Manual check

1. Run `pnpm vite --host 127.0.0.1 --port 5193 --strictPort`, then open `http://127.0.0.1:5193` in Chrome. A fresh session starts with Reference CNN at (16, 10) and 1,676,602 trainable parameters.
2. Open Presets, focus DiT-XL/2 and press Enter. The preview should describe the positional encoding, and the result should show (2, 8, 32, 32) and 674,834,720 trainable parameters.
3. Click Inside beside DiTBlock. Diagram details should be collapsed. Open it for the legend, then switch 3D → 2D → 3D. A browser without WebGL stays usable in 2D.
4. Open Memory and change FP32 to FP16. The reported bytes halve up to rounding. Open More columns to see per-layer activation figures. If the example differs on startup, choose Reference CNN to replace the saved draft.
