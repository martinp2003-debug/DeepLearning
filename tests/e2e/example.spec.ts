import { expect, test } from '@playwright/test'
import { revealLayers } from './helpers'

test.beforeEach(async ({ page }) => {
  await page.goto('/#/model')
  await page.evaluate(() => localStorage.removeItem('nn-dims:v1')) // forget the saved network, keep the returning-visitor flags
  await page.reload()
})

test('the demo plays a cat photo through the reference CNN, layer by layer', async ({ page }) => {
  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-reference-cnn').click()
  await page.getByTestId('example-button').click()
  const player = page.getByTestId('demo-player')
  await expect(player).toContainText('Is it a cat?')
  await page.getByTestId('demo-play').click() // pause
  await expect(page.getByTestId('demo-shape')).toHaveText('(16, 3, 128, 128)')
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(16, 64, 128, 128)')
  // The demo opens on the 3D view: the picture is in a card docked in its corner, the panel keeps only the text.
  await expect(page.getByTestId('network3d')).toBeVisible()
  await expect(page.getByTestId('demo-frame').locator('canvas')).toHaveCount(0)
  const card = page.getByTestId('demo-card')
  await expect(card.getByTestId('demo-before').locator('canvas')).toHaveCount(1) // the photo it starts from
  await expect(card.locator('canvas')).toHaveCount(1 + 8)
  await page.getByTestId('demo-card-toggle').click()
  await expect(card.locator('canvas')).toHaveCount(0)
  // On the table, the panel shows the picture itself and the current row is highlighted.
  await page.getByTestId('tab-table').click()
  await expect(page.getByTestId('demo-frame').locator('canvas')).toHaveCount(1 + 8)
  await expect(page.getByTestId('results-panel').locator('.bg-primary\\/10')).toContainText('Conv2d')
  for (let k = 0; k < 8; k++) await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(16, 10)')
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-output')).toBeVisible()
  await expect(page.getByTestId('demo-frame')).toContainText('cat')
  await page.getByTestId('demo-close').click()
  await expect(player).toHaveCount(0)
})

test('no demo button when the network matches no demo', async ({ page }) => {
  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-reference-cnn').click()
  await revealLayers(page)
  await page.getByTestId('clear-layers').click()
  await expect(page.getByTestId('example-button')).toHaveCount(0)
})

test('the BiLSTM demo shows token embeddings, both directions, and class scores', async ({ page }) => {
  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-bilstm').click()
  await page.getByTestId('example-button').click()
  await page.getByTestId('demo-play').click()
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(32, 100, 128)')
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(32, 128)')
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(32, 2)')
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-output')).toBeVisible()
})

test('after the output come the loss and the backprop, and the card never covers a label', async ({ page }) => {
  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-resnet18').click()
  await page.getByTestId('example-button').click()
  await page.getByTestId('demo-play').click()
  const player = page.getByTestId('demo-player')
  await page.getByTestId('demo-phase-loss').click()
  await expect(player).toHaveAttribute('data-phase', 'loss')
  await expect(page.getByTestId('loss-return')).toHaveText('gradients flow backward')
  await page.getByTestId('demo-next').click()
  await expect(player).toHaveAttribute('data-phase', 'backprop')
  await expect(page.getByTestId('demo-gradient')).toBeVisible()
  await expect(page.getByTestId('demo-next')).toBeDisabled()
  const card = (await page.getByTestId('demo-card').boundingBox())!
  for (const label of await page.locator('[data-testid^="label3d-"]:visible').all()) {
    const b = await label.boundingBox()
    if (b) expect(b.x < card.x + card.width && b.x + b.width > card.x && b.y < card.y + card.height && b.y + b.height > card.y).toBe(false)
  }
  // Back to the forward pass: the return path goes away.
  await page.getByTestId('demo-phase-forward').click()
  await expect(page.getByTestId('loss-return')).toHaveText('')
})

test('dense demos keep labels clear of one another and the card at 1100×700', async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 700 })
  for (const preset of ['yolov1', 'googlenet']) {
    await page.getByTestId('home-link').click()
    await page.getByTestId(`preset-${preset}`).click()
    await revealLayers(page)
    await page.getByTestId('example-button').click()
    await page.getByTestId('demo-play').click()
    const network = page.getByTestId('network3d')
    for (const phase of ['forward', 'loss', 'backprop']) {
      await page.getByTestId(`demo-phase-${phase}`).click()
      if (phase === 'forward') await page.getByTestId('demo-next').click()
      await expect(async () => {
        await expect(page.getByTestId('label3d-target')).toBeVisible({ timeout: 500 })
        const collisions = await network.evaluate((root) => {
          const card = root.querySelector('[data-testid="demo-card"]')!.getBoundingClientRect()
          const labels = [...root.querySelectorAll('[data-testid^="label3d-"], [data-testid="loss-return"]')]
            .filter((node) => getComputedStyle(node).visibility === 'visible')
            .map((node) => ({ id: node.getAttribute('data-testid'), box: node.getBoundingClientRect() }))
          const overlap = (a: DOMRect, b: DOMRect) =>
            Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 &&
            Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1
          return labels.flatMap(({ id, box }, i) => [
            ...(overlap(box, card) ? [[id, 'card']] : []),
            ...labels.slice(i + 1).filter((other) => overlap(box, other.box)).map((other) => [id, other.id]),
          ])
        })
        expect(collisions).toEqual([])
      }).toPass({ timeout: 5000 })
    }
  }
})
