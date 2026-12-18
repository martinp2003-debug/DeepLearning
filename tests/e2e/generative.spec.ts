import { expect, test, type Page } from '@playwright/test'

test('presets menu: generative groups, DCGAN generator computes to 3×64×64', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('presets-menu').click()
  for (const name of ['Image classification', 'Detection & segmentation', 'Sequences & Transformers', 'Generative'])
    await expect(page.getByRole('group', { name, exact: true })).toBeAttached()
  await expect(page.getByRole('group', { name: 'Generative', exact: true }).getByTestId('preset-dcgan-generator')).toBeAttached()

  const generator = page.getByTestId('preset-dcgan-generator')
  await expect(generator).toContainText('DCGAN generator')
  await expect(page.getByTestId('model-gallery').locator('button[data-testid^="preset-"] .katex')).toHaveCount(0)
  await generator.focus()
  await expect(page.getByTestId('preset-preview')).toContainText('3 576 704 parameters')
  await expect(page.getByTestId('preset-preview').locator('.katex')).toBeVisible()
  await page.keyboard.press('Enter')
  await page.getByTestId('calc-button').click()
  await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 3, 64, 64)')
  await expect(page.getByTestId('summary-total-params')).toContainText('3 576 704')
  await expect(page.getByTestId('summary-error')).toHaveCount(0)
})

async function openInside(page: Page, preset: string, layer: string) {
  await page.goto('/')
  await page.getByTestId('presets-menu').click()
  await page.getByTestId(`preset-${preset}`).click()
  await page.getByTestId('calc-button').click()
  await page.getByTestId(`inside-open-${layer}`).click()
  await expect(page.getByTestId('inside-mode-3d')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('inside-3d').locator('canvas')).toBeVisible()
}
const centre = async (page: Page, id: string) => {
  const b = (await page.getByTestId(`inside-node-${id}`).boundingBox())!
  return { x: b.x + b.width / 2, y: b.y + b.height / 2 }
}

test('inside view 3D: VAE, two heads and a noise input', async ({ page }) => {
  await openInside(page, 'vae-mnist', 'vae')
  for (const id of ['h', 'mu', 'logvar', 'sigma', 'eps', 'scale', 'add', 'z']) await expect(page.getByTestId(`inside-node-${id}`)).toBeVisible()
  expect((await centre(page, 'mu')).y).toBeLessThan((await centre(page, 'logvar')).y)
  await page.getByTestId('inside-node-mu').click()
  await expect(page.getByTestId('inside-node-mu')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByTestId('inside-node-shape')).toContainText('(64, 20)')
})

test('inside view 3D: the diffusion U-Net is drawn as a U and opens down to its attention', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 })
  await openInside(page, 'ldm-sd15-unet', 'unet')
  await expect(page.getByTestId('inside-node-mid')).toBeVisible()
  const [first, last, mid, up] = await Promise.all(['down0', 'down3', 'mid', 'up3'].map((id) => centre(page, id)))
  expect(last.y).toBeGreaterThan(first.y)
  expect(mid.y).toBeGreaterThan(last.y)
  expect(up.y).toBeLessThan(mid.y)
  expect(up.x).toBeGreaterThan(mid.x)
  await expect(page.getByTestId('inside-node-time')).toHaveCount(0)
  await page.getByRole('checkbox', { name: 'Show conditioning' }).check()
  await expect(page.getByTestId('inside-node-time')).toBeVisible()
  await page.getByRole('checkbox', { name: 'Show conditioning' }).uncheck()
  await page.getByTestId('inside-mode-2d').click()
  await expect(page.getByTestId('inside-graph-unet').getByText('3 skips')).toHaveCount(4)
  await expect(page.getByTestId('inside-node-text')).toHaveCount(0)
  await page.getByTestId('inside-mode-3d').click()

  for (const id of ['down0', 'attn0']) {
    await page.getByTestId(`inside-node-${id}`).focus()
    await page.keyboard.press('Enter')
  }
  await expect(page.getByTestId('inside-breadcrumb')).toContainText('Spatial transformer')
  await expect(page.getByTestId('inside-3d').locator('canvas')).toBeVisible()
})

test('ControlNet keeps the frozen encoder collapsed and lets students open its levels', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 })
  await openInside(page, 'controlnet-sd15', 'controlnet')
  await expect(page.getByTestId('inside-node-locked_mid')).toHaveCount(0)
  await expect(page.getByTestId('inside-node-locked_time')).toHaveCount(0)
  await page.getByTestId('inside-mode-2d').click()
  const locked = page.getByRole('button', { name: /^Locked encoder,/ })
  await locked.focus()
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('inside-node-locked_mid')).toBeVisible()
  await page.getByTestId('inside-node-locked_down').focus()
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('inside-node-down0')).toBeVisible()
})
