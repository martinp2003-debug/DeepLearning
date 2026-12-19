import { expect, test, type Page } from '@playwright/test'
import { openLayer } from './helpers'

const rows = (page: Page) => page.locator('[data-layer-type]')

async function pick(page: Page, query: string) {
  await expect(page.getByTestId('add-layer-search')).toBeFocused()
  await page.keyboard.type(query)
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('add-layer-dialog')).toHaveCount(0)
}

test('create from nothing: the 3D network grows with every layer, without Calculate', async ({ page }) => {
  await page.goto('/')
  await page.evaluate(() => localStorage.setItem('nn-dims:panel', 'hidden'))
  await page.getByTestId('create-image').click()
  await expect(page.getByTestId('left-panel')).toBeVisible()
  await expect(page.getByTestId('model-title')).toHaveText('My model')
  await expect(rows(page)).toHaveCount(0)
  await expect(page.getByTestId('key-idea')).toHaveCount(0)
  await page.getByTestId('tab-3d').click()
  const labels = page.locator('[data-testid^="label3d-"]')
  await expect(labels).toHaveCount(1) // the input alone

  await page.getByTestId('add-first-layer').click()
  await pick(page, 'conv')
  await expect(page.getByTestId('add-first-layer')).toHaveCount(0)
  await expect(labels).toHaveCount(2)
  await expect(page.getByTestId('summary-output-shape')).toHaveText('(16, 64, 30, 30)')

  // A layer that does not fit says why, in the panel and over the 3D view.
  await page.getByTestId('add-layer').click()
  await pick(page, 'lstm')
  await expect(page.getByTestId('network3d').getByRole('status')).toContainText('Layer 2 (LSTM) has an error')
  await rows(page).nth(1).getByRole('button', { name: 'Delete' }).click()
  await expect(rows(page)).toHaveCount(1)
})

test('starting over never loses a hand-made network', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('create-vector').click()
  await page.getByTestId('add-layer').click()
  await pick(page, 'linear')
  await page.getByTestId('home-link').click()
  await page.getByTestId('create-custom').click()
  await expect(page.getByTestId('input-dim-1')).toBeVisible() // the size is the first thing to choose
  await expect(rows(page)).toHaveCount(0)
  await page.getByTestId('undo-reset').click()
  await expect(rows(page)).toHaveCount(1)
  await expect(page.getByTestId('summary-output-shape')).toContainText('(16, ')
})

test('the panel shows parameters of one layer at a time, and can be hidden', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('preset-reference-cnn').click()
  await expect(page.locator('[id^="param-"]')).toHaveCount(0)
  await openLayer(page, 'c1')
  await expect(page.getByTestId('param-c1-out_channels')).toBeVisible()
  await openLayer(page, 'c2')
  await expect(page.getByTestId('param-c1-out_channels')).toHaveCount(0)

  await page.getByTestId('panel-toggle').click()
  await expect(page.getByTestId('left-panel')).toBeHidden()
  await page.reload()
  await expect(page.getByTestId('left-panel')).toBeHidden()
  await page.getByTestId('panel-toggle').click()
  await expect(page.getByTestId('left-panel')).toBeVisible()
})

test('the 3D view shows only the active layer number while Layers is open', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('preset-reference-cnn').click()
  await page.getByTestId('tab-3d').click()
  const first = page.getByTestId('label3d-c1')
  const second = page.getByTestId('label3d-c2')
  await expect(first.locator('[data-layer-details]')).toBeVisible()
  await page.getByTestId('panel-toggle').click()
  await expect(first).toBeHidden()
  await openLayer(page, 'c1')
  await expect(first.locator('[data-layer-number]')).toHaveText('#1')
  await expect(first.locator('[data-layer-number]')).toBeVisible()
  await expect(first.locator('[data-layer-details]')).toBeHidden()
  await expect(second).toBeHidden()
  await page.getByTestId('panel-toggle').click()
  await expect(first.locator('[data-layer-details]')).toBeVisible()
  await expect(second.locator('[data-layer-details]')).toBeVisible()
})

test('the loss compares the output with a target; its label and its link both explain it', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('preset-yolov1').click()
  await page.getByTestId('tab-3d').click()
  const label = page.getByTestId('label3d-loss')
  const details = page.getByTestId('key-idea-details')
  await expect(label).toContainText('boxes + confidence + classes')
  await expect(page.getByTestId('label3d-target')).toContainText('the real boxes and classes')
  await expect(details).toBeHidden()
  const back = page.getByTestId('loss-return')
  await expect(back).toBeHidden()
  await label.hover()
  await expect(back).toBeVisible()
  await label.click()
  await expect(details).toBeVisible()

  // Short network: the link is away from the edge, so right under its label.
  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-lenet5').click()
  await expect(label).toBeVisible()
  await expect(details).toBeHidden()
  // Retried: the label may still move while the camera frames the network.
  await expect(async () => {
    const b = (await label.boundingBox())!
    await page.mouse.click(b.x + b.width / 2, b.y + b.height + 20)
    await expect(details).toBeVisible({ timeout: 500 })
  }).toPass({ timeout: 5000 })
})
