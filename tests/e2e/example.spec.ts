import { expect, test } from '@playwright/test'

test.beforeEach(async ({ page }) => {
  await page.goto('/')
  await page.evaluate(() => localStorage.removeItem('nn-dims:v1')) // forget the saved network, keep the returning-visitor flags
  await page.reload()
})

test('the demo plays a cat photo through the reference CNN, layer by layer', async ({ page }) => {
  await page.getByTestId('presets-menu').click()
  await page.getByTestId('preset-reference-cnn').click()
  await page.getByTestId('example-button').click()
  const player = page.getByTestId('demo-player')
  await expect(player).toContainText('Is it a cat?')
  await page.getByTestId('demo-play').click() // pause
  await expect(page.getByTestId('demo-shape')).toHaveText('(16, 3, 128, 128)')
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(16, 64, 128, 128)')
  // The demo opens on the 3D view (output shown as a floating card there): the panel keeps only the text.
  await expect(page.getByTestId('network3d')).toBeVisible()
  await expect(page.getByTestId('demo-frame').locator('canvas')).toHaveCount(0)
  // On the table, the panel shows the output itself and the current row is highlighted.
  await page.getByTestId('tab-table').click()
  await expect(page.getByTestId('demo-frame').locator('canvas')).toHaveCount(8)
  await expect(page.getByTestId('results-panel').locator('.bg-primary\\/10')).toContainText('Conv2d')
  for (let k = 0; k < 8; k++) await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(16, 10)')
  await expect(page.getByTestId('demo-output')).toBeVisible()
  await expect(page.getByTestId('demo-frame')).toContainText('cat')
  await page.getByTestId('demo-close').click()
  await expect(player).toHaveCount(0)
})

test('no demo button when the network matches no demo', async ({ page }) => {
  await page.getByTestId('presets-menu').click()
  await page.getByTestId('preset-reference-cnn').click()
  await page.getByTestId('clear-layers').click()
  await expect(page.getByTestId('example-button')).toHaveCount(0)
})

test('the BiLSTM demo shows token embeddings, both directions, and class scores', async ({ page }) => {
  await page.getByTestId('presets-menu').click()
  await page.getByTestId('preset-bilstm').click()
  await page.getByTestId('example-button').click()
  await page.getByTestId('demo-play').click()
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(32, 100, 128)')
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(32, 128)')
  await page.getByTestId('demo-next').click()
  await expect(page.getByTestId('demo-shape')).toHaveText('(32, 2)')
  await expect(page.getByTestId('demo-output')).toBeVisible()
})
