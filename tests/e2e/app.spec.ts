import { expect, test, type Page } from '@playwright/test'

/** Conv-only draft so the tests do not depend on other layer types being registered. */
const draft = {
  v: 1,
  dtype: 'fp32',
  draft: {
    framework: 'pytorch',
    input: ['16', '3', '128', '128'],
    layers: [
      { id: 'c1', type: 'Conv2d', params: { out_channels: '64', kernel_size: '7', stride: '1', padding: '3', dilation: '1', groups: '1', bias: true } },
      { id: 'c2', type: 'Conv2d', params: { out_channels: '32', kernel_size: '3', stride: '1', padding: '0', dilation: '1', groups: '1', bias: true } },
    ],
  },
}

async function seed(page: Page) {
  await page.addInitScript((d) => {
    if (!localStorage.getItem('nn-dims:v1')) localStorage.setItem('nn-dims:v1', JSON.stringify(d))
    if (!localStorage.getItem('nn-dims:theme')) localStorage.setItem('nn-dims:theme', 'light')
  }, draft)
  await page.goto('/')
}

const total = (page: Page) => page.getByTestId('result-row-c1').locator('td').nth(6)

test('typing keeps focus and caret, does not compute until Ctrl+Enter', async ({ page }) => {
  await seed(page)
  const field = page.getByTestId('param-c1-out_channels')
  await expect(page.getByTestId('dirty-indicator')).toHaveCount(0)
  await expect(total(page)).toHaveText('9 472') // 3*64*49 + 64

  await field.click()
  await field.fill('')
  await page.keyboard.type('512')
  await expect(field).toBeFocused()
  await expect(field).toHaveValue('512')
  await page.keyboard.press('ArrowLeft')
  await page.keyboard.type('1') // caret moved: insertion in the middle, not at the end
  await expect(field).toHaveValue('5112')
  await field.fill('')
  await field.focus()
  await page.keyboard.type('1024')
  await expect(field).toBeFocused()
  await expect(field).toHaveValue('1024')

  await expect(page.getByTestId('dirty-indicator')).toBeVisible()
  await expect(total(page)).toHaveText('9 472') // unchanged

  await page.keyboard.press('Control+Enter')
  await expect(total(page)).toHaveText('151 552') // 3*1024*49 + 1024
  await expect(page.getByTestId('dirty-indicator')).toHaveCount(0)
})

test('emptying a field is allowed; Calculate reports the error and keeps old results', async ({ page }) => {
  await seed(page)
  const field = page.getByTestId('param-c1-out_channels')
  await field.fill('')
  await expect(field).toHaveValue('')
  await expect(field).toBeFocused()
  await expect(total(page)).toHaveText('9 472')
  await page.getByTestId('calc-button').click()
  await expect(page.getByTestId('parse-errors')).toBeVisible()
  await expect(field).toHaveAttribute('aria-invalid', 'true')
  await expect(total(page)).toHaveText('9 472')
  await field.fill('8')
  await page.getByTestId('calc-button').click()
  await expect(page.getByTestId('parse-errors')).toHaveCount(0)
  await expect(total(page)).toHaveText('1 184') // 3*8*49 + 8
})

test('row expands to show the explanation', async ({ page }) => {
  await seed(page)
  await page.getByTestId('result-row-c1').click()
  await expect(page.getByTestId('explain-c1')).toBeVisible()
  await expect(page.getByTestId('explain-c1').locator('.katex').first()).toBeVisible()
})

test('draft is restored from localStorage after reload', async ({ page }) => {
  await seed(page)
  await page.getByTestId('param-c1-out_channels').fill('77')
  await page.waitForTimeout(600) // debounce 400 ms
  await page.reload()
  await expect(page.getByTestId('param-c1-out_channels')).toHaveValue('77')
})

test('layers: add, duplicate, move with Alt+ArrowDown, delete', async ({ page }) => {
  await seed(page)
  const rows = page.locator('[data-testid^="layer-row-"]')
  await expect(rows).toHaveCount(2)
  await page.getByTestId('layer-dup-c1').click()
  await expect(rows).toHaveCount(3)
  await page.getByTestId('param-c1-kernel_size').focus()
  await page.keyboard.press('Alt+ArrowDown')
  await expect(rows.nth(1)).toHaveAttribute('data-testid', 'layer-row-c1')
  await expect(page.getByTestId('param-c1-kernel_size')).toBeFocused()
  await page.getByTestId('layer-del-c1').click()
  await expect(rows).toHaveCount(2)
  await page.getByTestId('add-layer').click()
  await page.getByTestId('add-layer-search').fill('conv1d')
  await page.keyboard.press('Enter')
  await expect(rows).toHaveCount(3)
})

test('dark mode toggle', async ({ page }) => {
  await seed(page)
  const html = page.locator('html')
  await expect(html).not.toHaveClass(/dark/)
  await page.getByTestId('theme-toggle').click()
  await expect(html).toHaveClass(/dark/)
  await page.reload()
  await expect(html).toHaveClass(/dark/)
})

test('3D view: every layer keeps a visible label', async ({ page }) => {
  await seed(page)
  await page.getByTestId('presets-menu').click()
  await page.getByTestId('preset-transformer-decoder').click()
  await page.getByTestId('tab-3d').click()
  const labels = page.locator('[data-testid^="label3d-"]')
  await expect(labels).toHaveCount(4) // input + 3 layers
  for (const l of await labels.all()) await expect(l).toBeVisible()
})
