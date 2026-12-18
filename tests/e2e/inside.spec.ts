import { expect, test, type Page } from '@playwright/test'
import type { Architecture } from '../../src/engine'

async function importModel(page: Page, input: number[], layers: Architecture['layers']) {
  await page.addInitScript(() => localStorage.setItem('nn-dims:theme', 'light'))
  await page.goto('/#/model')
  await page.getByTestId('file-menu').click()
  await page.getByTestId('import-json-item').click()
  await page.getByTestId('import-json-text').fill(JSON.stringify({ version: 1, framework: 'pytorch', input, layers }))
  await page.getByTestId('import-json-apply').click()
  await page.getByTestId('calc-button').click()
}

async function importTransformerStack(page: Page, kind: 'encoder' | 'decoder') {
  const attention = { num_layers: 2, nhead: 8, dim_feedforward: 1024, dropout: 0.1 }
  await importModel(page, [16, 64], [
    { id: 'embedding', type: 'Embedding', params: { num_embeddings: 10000, embedding_dim: 256 } },
    kind === 'encoder'
      ? { id: 'encoder', type: 'TransformerEncoder', params: attention }
      : { id: 'decoder', type: 'TransformerDecoder', params: { ...attention, cross_attention: false } },
    { id: 'fc', type: 'Linear', params: { out_features: kind === 'encoder' ? 2 : 10000 } },
  ])
}

async function loadPreset(page: Page, id: string) {
  await page.addInitScript(() => {
    if (!localStorage.getItem('nn-dims:theme')) localStorage.setItem('nn-dims:theme', 'light')
  })
  await page.goto('/#/model')
  await page.getByTestId('home-link').click()
  await page.getByTestId(`preset-${id}`).click()
}

test('inside view: BiLSTM cell and unrolled view, Esc closes', async ({ page }) => {
  await loadPreset(page, 'bilstm')
  await page.getByTestId('inside-open-bilstm').click()
  const dlg = page.getByTestId('inside-view')
  await expect(dlg).toBeVisible()
  await expect(dlg).toContainText('Inside LSTM')
  // 3D opens first: a canvas, with HTML labels on top.
  await expect(page.getByTestId('inside-mode-3d')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('inside-3d').locator('canvas')).toBeVisible()
  await expect(page.getByTestId('inside-node-sum')).toBeVisible()
  await expect(page.getByTestId('inside-repeat')).toContainText('× 2 directions')
  // Gate pre-activations (N, 4H) before the split into 4 gates of (N, H).
  await expect(page.getByTestId('inside-node-sum')).toContainText('(32, 256)')
  await expect(page.getByTestId('inside-node-split')).toContainText('4 × (32, 64)')
  await expect(page.getByTestId('inside-node-x')).toContainText('(32, 128)')

  // Clicking a node shows its formula and the tensors it owns.
  await page.getByTestId('inside-node-ih').click()
  const details = page.getByTestId('inside-node-details')
  await expect(details).toContainText('weight_ih_l0')
  await expect(details).toContainText('33 024')
  await expect(details.locator('.katex').first()).toBeVisible()

  await page.getByTestId('inside-view-unrolled').click()
  await expect(page.getByTestId('inside-unrolled').locator('canvas')).toBeVisible()
  await expect(page.getByTestId('unrolled-y')).toBeVisible()
  await expect(page.getByTestId('unrolled-y')).toContainText('(32, 128)')
  // Nothing selected: the details are open by default, with a hint.
  await expect(page.getByTestId('inside-select-hint')).toBeVisible()
  await expect(page.getByTestId('inside-unrolled-panel')).toBeVisible()
  await expect(page.getByTestId('inside-unrolled-panel')).toContainText('99 328')

  await page.keyboard.press('Escape')
  await expect(dlg).toHaveCount(0)
  await expect(page.getByTestId('dirty-indicator')).toHaveCount(0)
})

test('inside view: stacked LSTM distinguishes layer 0 and layer 1', async ({ page }) => {
  await importModel(page, [32, 50, 16], [
    { id: 'lstm', type: 'LSTM', params: { hidden_size: 128, num_layers: 2, bidirectional: false, return_sequences: false } },
    { id: 'fc', type: 'Linear', params: { out_features: 10 } },
  ])
  await page.getByTestId('inside-open-lstm').click()
  const dlg = page.getByTestId('inside-view')
  await expect(dlg).toBeVisible()
  await expect(page.getByTestId('inside-graph-pick-0')).toContainText('Layer 0 · in 16')
  await expect(page.getByTestId('inside-graph-pick-1')).toContainText('Layer 1 · in 128')
  await expect(page.getByTestId('inside-node-x')).toContainText('(32, 16)')
  await expect(page.getByTestId('inside-node-ih')).toContainText('8 704 params')

  await page.getByTestId('inside-graph-pick-1').click()
  await expect(page.getByTestId('inside-node-x')).toContainText('ht(0)')
  await expect(page.getByTestId('inside-node-x')).toContainText('from layer 0')
  await expect(page.getByTestId('inside-node-x')).toContainText('(32, 128)')
  await expect(page.getByTestId('inside-node-ih')).toContainText('ht(0)')
  await expect(page.getByTestId('inside-node-ih')).toContainText('66 048 params')

  await page.keyboard.press('Escape')
  await expect(dlg).toHaveCount(0)
})

test('inside view: Transformer encoder, drill into self-attention, Esc closes', async ({ page }) => {
  await importTransformerStack(page, 'encoder')
  // From the expanded explanation this time.
  await page.getByTestId('result-row-encoder').click()
  await page.getByTestId('explain-inside-encoder').click()
  const dlg = page.getByTestId('inside-view')
  await expect(dlg).toBeVisible()
  await expect(page.getByTestId('inside-repeat')).toContainText('× 2 layers')
  await expect(page.getByTestId('inside-3d').locator('canvas')).toBeVisible()
  await expect(page.getByTestId('inside-node-norm1')).toContainText('(16, 64, 256)')
  await expect(page.getByTestId('inside-select-hint')).toContainText('Select a block to inspect its formula and tensors')
  await expect(page.getByTestId('inside-param-sum')).toBeVisible()
  await expect(page.getByTestId('inside-param-sum')).toContainText('1 579 520')

  // Keyboard: focus the self-attention block and press Enter to open it.
  await page.getByTestId('inside-node-sa').focus()
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('inside-breadcrumb')).toContainText('Self-attention')
  await expect(page.getByTestId('inside-node-qh')).toContainText('(16, 8, 64, 32)')
  await expect(page.getByTestId('inside-node-scores')).toContainText('(16, 8, 64, 64)')
  for (const l of await page.locator('[data-testid^="inside-node-"]').all()) await expect(l).toBeVisible()
  await expect(page.getByTestId('inside-facts')).toBeVisible()
  await expect(page.getByTestId('inside-facts')).toContainText('Head size')
  await expect(page.getByTestId('inside-attention-size')).toContainText('524 288 elements')
  await expect(page.getByTestId('inside-attention-size')).toContainText('2.097 MB in FP32')

  await page.getByTestId('inside-back').click()
  await expect(page.getByTestId('inside-node-ffn')).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(dlg).toHaveCount(0)
})

test('inside view opens from the selected block in the 3D view', async ({ page }) => {
  await importTransformerStack(page, 'decoder')
  await page.getByTestId('result-row-decoder').click() // selects the layer
  await page.getByTestId('tab-3d').click()
  await expect(page.getByTestId('label3d-decoder')).toBeVisible()
  await page.getByTestId('open-inside-3d').click()
  await expect(page.getByTestId('inside-view')).toContainText('Inside TransformerDecoder')
  await expect(page.getByTestId('inside-node-sa')).toBeVisible() // GPT-style decoder: no memory input (cross_attention = false)
  await expect(page.getByTestId('inside-node-mem')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('inside-view')).toHaveCount(0)
})

test('inside view: the 2D toggle keeps the diagram, the selection and the drill-down', async ({ page }) => {
  await importTransformerStack(page, 'encoder')
  await page.getByTestId('inside-open-encoder').click()
  await page.getByTestId('inside-node-sa').focus()
  await page.keyboard.press('Enter')
  await page.getByTestId('inside-node-scores').click()
  await expect(page.getByTestId('inside-node-shape')).toContainText('(16, 8, 64, 64)')

  await page.getByTestId('inside-mode-2d').click()
  await expect(page.getByTestId('inside-3d')).toHaveCount(0)
  await expect(page.locator('svg[data-testid="inside-graph-self_attn"]')).toBeVisible()
  await expect(page.getByTestId('inside-node-scores')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByTestId('inside-breadcrumb')).toContainText('Self-attention')

  await page.getByTestId('inside-mode-3d').click()
  await expect(page.getByTestId('inside-3d').locator('canvas')).toBeVisible()
  await expect(page.getByTestId('inside-node-scores')).toHaveAttribute('aria-pressed', 'true')
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('inside-view')).toHaveCount(0)
})

test('inside view 3D: double-click drills down, dragging does not select, reset view', async ({ page }) => {
  await importTransformerStack(page, 'encoder')
  await page.getByTestId('inside-open-encoder').click()
  const label = page.getByTestId('inside-node-ffn')
  await expect(label).toBeVisible()
  const before = await label.getAttribute('style')

  // Orbit from an empty corner: the labels follow the camera, nothing gets selected.
  const box = (await page.getByTestId('inside-3d').boundingBox())!
  await page.mouse.move(box.x + 30, box.y + box.height - 20)
  await page.mouse.down()
  await page.mouse.move(box.x + 130, box.y + box.height - 60, { steps: 4 })
  await page.mouse.up()
  await expect.poll(() => label.getAttribute('style')).not.toBe(before)
  await expect(page.locator('[data-testid^="inside-node-"][aria-pressed="true"]')).toHaveCount(0)
  await page.getByTestId('inside-reset-view').click()
  await expect.poll(() => label.getAttribute('style')).toBe(before)

  await label.dblclick()
  await expect(page.getByTestId('inside-breadcrumb')).toContainText('Feed-forward network')
  await expect(page.getByTestId('inside-node-l1')).toContainText('(16, 64, 1024)')
})

test('inside view falls back to 2D without WebGL', async ({ page }) => {
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, type: string, ...rest: unknown[]) {
      return type.startsWith('webgl') ? null : (original as (...a: unknown[]) => unknown).call(this, type, ...rest)
    } as typeof original
  })
  await loadPreset(page, 'bilstm')
  await page.getByTestId('inside-open-bilstm').click()
  await expect(page.getByTestId('inside-mode-2d')).toHaveAttribute('aria-checked', 'true')
  await expect(page.locator('svg[data-testid="inside-graph-layer0"]')).toBeVisible()
  await page.keyboard.press('Escape')
  await page.getByTestId('tab-3d').click()
  await expect(page.getByText('3D view requires WebGL.', { exact: false })).toBeVisible()
  await page.getByTestId('tab-table').click()
  await expect(page.getByTestId('inside-open-bilstm')).toBeVisible()
})

test('inside view: the last hovered block stays in the panel, "Open" works without clicking it', async ({ page }) => {
  await importTransformerStack(page, 'encoder')
  await page.getByTestId('inside-open-encoder').click()
  const canvas = page.getByTestId('inside-canvas')
  const details = page.getByTestId('inside-details')
  await expect(page.getByTestId('inside-node-sa')).toBeVisible()
  // The opening click may leave the pointer over a block: park it on an empty corner first.
  const corner = (await canvas.boundingBox())!
  await page.mouse.click(corner.x + 4, corner.y + corner.height - 4)
  await expect(page.getByTestId('inside-diagram-details')).toBeVisible()

  // Hover a composite block, then leave it for empty canvas: still displayed.
  await page.getByTestId('inside-node-sa').hover()
  await expect(page.getByTestId('inside-node-details')).toContainText('self-attention')
  const box = (await canvas.boundingBox())!
  await page.mouse.move(box.x + 4, box.y + box.height - 4, { steps: 5 })
  await expect(page.getByTestId('inside-node-details')).toContainText('self-attention')

  // Travel to the right panel and open the block without ever clicking it in 3D.
  const open = page.getByTestId('inside-open-block')
  await open.hover()
  await expect(page.getByTestId('inside-node-details')).toContainText('self-attention')
  await open.click()
  await expect(page.getByTestId('inside-breadcrumb')).toContainText('Self-attention')
  // Drilling in resets to the overview.
  await expect(page.getByTestId('inside-diagram-details')).toBeVisible()

  // "← Diagram details" returns to the overview.
  await page.getByTestId('inside-back').click()
  const ffn = page.getByTestId('inside-node-ffn')
  await ffn.hover()
  await expect(page.getByTestId('inside-node-details')).toBeVisible()
  await page.mouse.move(box.x + 4, box.y + box.height - 4, { steps: 5 })
  await page.getByTestId('inside-back-to-diagram').click()
  await expect(page.getByTestId('inside-diagram-details')).toBeVisible()
  await expect(page.getByTestId('inside-node-details')).toHaveCount(0)

  // A click (not a drag) on empty canvas also returns to the overview; a drag does not.
  await ffn.hover()
  await expect(page.getByTestId('inside-node-details')).toBeVisible()
  await page.mouse.move(box.x + 4, box.y + box.height - 4)
  await page.mouse.down()
  await page.mouse.move(box.x + 40, box.y + box.height - 30, { steps: 5 })
  await page.mouse.up()
  await expect(page.getByTestId('inside-node-details')).toBeVisible()
  await page.mouse.click(box.x + 4, box.y + box.height - 4)
  await expect(page.getByTestId('inside-diagram-details')).toBeVisible()
  await expect(details.getByTestId('inside-node-details')).toHaveCount(0)
})

test('inside view: a clicked block stays in the panel while the pointer crosses other blocks', async ({ page }) => {
  await importTransformerStack(page, 'encoder')
  await page.getByTestId('inside-open-encoder').click()
  const canvas = page.getByTestId('inside-canvas')
  await expect(page.getByTestId('inside-node-sa')).toBeVisible()
  const box = (await canvas.boundingBox())!
  await page.mouse.click(box.x + 4, box.y + box.height - 4)

  // Click self-attention, then pass over the feed-forward block on the way to the panel.
  await page.getByTestId('inside-node-sa').click()
  await expect(page.getByTestId('inside-node-details')).toContainText('self-attention')
  await page.getByTestId('inside-node-ffn').hover()
  await expect(page.getByTestId('inside-node-details')).toContainText('self-attention')
  await page.getByTestId('inside-open-block').click()
  await expect(page.getByTestId('inside-breadcrumb')).toContainText('Self-attention')

  // Without a click, hovering still previews: an empty-canvas click unpins first.
  await page.getByTestId('inside-back').click()
  await page.mouse.click(box.x + 4, box.y + box.height - 4)
  await page.getByTestId('inside-node-ffn').hover()
  await expect(page.getByTestId('inside-node-details')).not.toContainText('self-attention')
})
