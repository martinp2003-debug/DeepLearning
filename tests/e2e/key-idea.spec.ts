import { expect, test, type Page } from '@playwright/test'

async function load(page: Page, preset: string) {
  await page.getByTestId('home-link').click()
  await page.getByTestId(`preset-${preset}`).click()
}
const chip = (page: Page, id: string, type: string) =>
  page.getByTestId(`result-row-${id}`).getByText(type, { exact: true }).evaluate((e) => getComputedStyle(e).backgroundColor)

test('YOLOv1 states its key idea, and opens its loss term by term only on demand', async ({ page }) => {
  await page.goto('/#/model')
  await load(page, 'yolov1')
  const bar = page.getByTestId('key-idea')
  await expect(bar).toContainText('single loss trains boxes, confidence and classes together')
  await expect(page.getByTestId('key-idea-details')).toBeHidden()
  await bar.locator('summary').click()
  await expect(page.getByTestId('key-idea-details')).toBeVisible()
  await expect(bar.locator('.katex')).toHaveCount(6)
  await expect(bar.locator('.katex-error')).toHaveCount(0)

  // Another model starts closed again; an emptied network has no key idea.
  await load(page, 'resnet50')
  await expect(page.getByTestId('key-idea-details')).toBeHidden()
  await page.getByTestId('panel-toggle').click()
  await page.getByTestId('clear-layers').click()
  await expect(bar).toHaveCount(0)
})

test('a plain layer, an openable block and the key block have three different colours', async ({ page }) => {
  await page.goto('/#/model')
  await load(page, 'mask-rcnn')
  const colors = await Promise.all([chip(page, 'stem_conv', 'Conv2d'), chip(page, 'stage1_1', 'Bottleneck'), chip(page, 'roi_heads', 'RoIHeads')])
  expect(new Set(colors).size).toBe(3)

  await page.getByTestId('color-key-button').click()
  await expect(page.getByTestId('color-key')).toContainText('open it to see inside')
  await page.keyboard.press('Escape')
  await page.getByTestId('tab-3d').click()
  await expect(page.getByTestId('label3d-roi_heads')).toContainText('RoIHeads ↗')
})

test('the Inside legend explains the colours seen through a glass box', async ({ page }) => {
  await page.goto('/#/model')
  await load(page, 'resnet50')
  await page.getByTestId('inside-open-stage1_1').click()
  const legend = page.getByRole('list', { name: 'Legend' })
  await expect(legend).toContainText('Group of steps')
  await expect(legend).toContainText('Convolution')
})
