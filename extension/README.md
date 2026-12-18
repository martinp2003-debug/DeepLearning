# NN Dims — Chrome Side Panel Extension

A personal Manifest V3 Chrome extension that keeps your neural network layers in Chrome's side panel while reading papers or courses, computing tensor shapes, parameter counts, and memory estimates completely offline using the shared `@/engine` and `@/presets` modules.

## Features

- **Side panel (`chrome.sidePanel`)**: stays open while you browse without closing on blur.
- **Full layer engine**: input tensor editor, PyTorch / Keras conventions, FP64 / FP32 / FP16 / BF16 / INT8 precision, all built-in layer types from the registry (respecting conditional `ParamDef.visible` fields).
- **Explicit calculation**: typing never triggers recalculation or steals focus; empty fields are allowed while editing; press **Calculate** or **⌘/Ctrl+Enter** to update results.
- **Progressive disclosure**: calm default view with output shape, trainable parameters, weights memory, and activations; expand **MiB & inference**, **Training** (optimizer & mixed precision), or per-layer **Details** (weights/biases, buffers, activations, plain-text formulas) on demand.
- **Presets, PyTorch & JSON**: load grouped presets, paste PyTorch code via the static parser (never `eval`), or import/copy JSON.
- **Persistence & saved models**: debounced autosave in `chrome.storage.local` plus a simple named saved-models switcher.
- **Minimal permissions**: only `sidePanel` and `storage` — no host permissions, no network requests, no content scripts, no remote code, no KaTeX/eval.

## Build & Install in Chrome

1. From the repository root, install dependencies and build the extension:

   ```sh
   pnpm install
   pnpm build:extension
   ```

   This outputs the unpacked MV3 bundle into `extension/dist/`.

2. Open Chrome and navigate to `chrome://extensions`.
3. Enable **Developer mode** (top-right toggle).
4. Click **Load unpacked** and select the `extension/dist` folder.
5. Click the **NN Dims** toolbar icon to open the side panel.

After making changes to the code, re-run `pnpm build:extension` and click the reload button on the extension card in `chrome://extensions`.

## Tests

- Unit tests (state, storage serialization, saved models, formatting): `pnpm vitest run`
- Chromium extension E2E test (loads `extension/dist` in real Chromium): `pnpm test:extension`
