/** Journeys of a first-time student (docs/ux-review.md). Real keys and clicks, no seeded shortcuts. */
import { expect, test, type Locator, type Page } from '@playwright/test'
import { openInput, openLayer, revealLayers } from './helpers'

const rows = (page: Page) => page.locator('[data-layer-type]')
const field = (row: Locator, key: string) => row.locator(`[id^="param-"][id$="-${key}"]`)
const summary = (page: Page) => page.getByTestId('summary-total-params')

async function seed(page: Page, layers: unknown[], input = ['16', '3', '128', '128']) {
  await page.addInitScript((d) => {
    if (!localStorage.getItem('nn-dims:v1')) localStorage.setItem('nn-dims:v1', JSON.stringify(d))
  }, { v: 1, dtype: 'fp32', draft: { framework: 'pytorch', input, layers } })
  await page.goto('/#/model')
}
const conv = (id: string, p = {}) => ({ id, type: 'Conv2d', params: { out_channels: '64', kernel_size: '3', stride: '1', padding: '0', dilation: '1', groups: '1', bias: true, ...p } })
const linear = (id: string, n = '10') => ({ id, type: 'Linear', params: { out_features: n, bias: true } })

/** Open the dialog, search, Enter. Returns the new row. */
async function add(page: Page, query: string) {
  const n = await rows(page).count()
  await page.getByTestId('add-layer').click()
  await expect(page.getByTestId('add-layer-search')).toHaveValue('')
  await page.keyboard.type(query)
  await page.keyboard.press('Enter')
  await expect(rows(page)).toHaveCount(n + 1)
  await expect(page.getByTestId('add-layer-dialog')).toHaveCount(0)
  return rows(page).nth(n)
}

test('journey 1: build the reference CNN from scratch and match the preset', async ({ page }) => {
  await page.goto('/#/model')
  await expect(page.getByTestId('intro')).toBeVisible()
  await page.getByTestId('intro-dismiss').click()
  await revealLayers(page)
  await page.getByTestId('clear-layers').click()

  for (const [out, k, p] of [['64', '7', '3'], ['32', '5', '0'], ['16', '3', '0']]) {
    // "conv" picks Conv2d because the tensor is an image, and the first field is ready to type in.
    const c = await add(page, 'conv')
    await expect(c).toHaveAttribute('data-layer-type', 'Conv2d')
    await expect(field(c, 'out_channels')).toBeFocused()
    await page.keyboard.type(out)
    await page.keyboard.press('Tab')
    await page.keyboard.type(k)
    await field(c, 'padding').fill(p)
    await expect(await add(page, 'maxpool')).toHaveAttribute('data-layer-type', 'MaxPool2d')
  }
  await add(page, 'flatten')
  await field(await add(page, 'dense'), 'out_features').fill('512')
  await field(await add(page, 'linear'), 'out_features').fill('10')
  await page.getByTestId('calc-button').click()
  await expect(summary(page)).toHaveText('1 676 602')
  await expect(page.getByTestId('summary-output-shape')).toHaveText('(16, 10)')

  await page.locator('[data-testid^="result-row-"]').first().click()
  await expect(page.locator('[data-testid^="explain-symbols-"]')).toContainText('kernel_size')

  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-reference-cnn').click()
  await expect(summary(page)).toHaveText('1 676 602')
  await page.reload()
  await expect(page.getByTestId('intro')).toHaveCount(0)
})

test('journey 2: the explanation shows what the last change did', async ({ page }) => {
  await seed(page, [conv('a')])
  await page.getByTestId('result-row-a').click()
  await expect(page.getByTestId('explain-change-a')).toHaveCount(0)
  await openLayer(page, 'a')
  await page.getByTestId('param-a-stride').fill('2')
  await expect(page.getByTestId('explain-change-a')).toHaveCount(0) // typing never computes
  await page.keyboard.press('Control+Enter')
  await expect(page.getByTestId('explain-change-a')).toContainText('(16, 64, 126, 126) → (16, 64, 63, 63)')
})

test('journey 3: the explanation says why Keras counts an LSTM differently', async ({ page }) => {
  await seed(page, [{ id: 'r', type: 'LSTM', params: { hidden_size: '64', num_layers: '2', bidirectional: true, bias: true, return_sequences: true, proj_size: '0' } }], ['32', '100', '128'])
  await page.getByTestId('result-row-r').click()
  const note = page.getByTestId('explain-framework-r')
  await expect(note).toBeHidden()
  await page.getByText('PyTorch vs Keras', { exact: true }).click()
  await expect(note).toBeVisible()
  await expect(note).toContainText('Keras counts 197 632 parameters here, 1 024 fewer')
  await expect(note).toContainText('two bias vectors')
  await page.getByTestId('framework-keras').click()
  await page.getByTestId('calc-button').click()
  await expect(summary(page)).toHaveText('197 632')
  await expect(note).toContainText('PyTorch counts 198 656 parameters here, 1 024 more')
})

test('journey 5: import without an input shape, with one unsupported line', async ({ page }) => {
  await seed(page, [], ['16', '64'])
  await page.getByTestId('file-menu').click()
  await page.getByTestId('import-pytorch-item').click()
  await page.getByTestId('import-pytorch-text').fill(`class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3)
        self.norm = nn.LocalResponseNorm(2)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(8 * 30 * 30, 10)`)
  await page.getByTestId('import-pytorch-analyze').click()
  await expect(page.getByTestId('import-pytorch-input')).toHaveValue('16, 64')
  await expect(page.getByTestId('import-pytorch-input-note')).toContainText('Conv2d cannot read a tensor with 2 dimensions')
  await page.getByTestId('import-pytorch-input').fill('16, 3, 32, -32')
  await expect(page.getByTestId('import-pytorch-apply')).toBeDisabled()
  await expect(page.getByTestId('import-pytorch-input-note')).toContainText('positive whole dimensions')
  await page.getByTestId('import-pytorch-input').fill('16, 3, 32, 3.2')
  await expect(page.getByTestId('import-pytorch-apply')).toBeDisabled()
  await page.getByTestId('import-pytorch-input').fill('(1, 3, 32, 32)')
  await expect(page.getByTestId('import-pytorch-input-note')).toHaveText('')
  await page.getByTestId('import-pytorch-apply').click()
  await expect(page.getByTestId('summary-output-shape')).toHaveText('(1, 10)')
  const skipped = page.getByTestId('import-skipped')
  await expect(skipped.getByText('nn.LocalResponseNorm(2)', { exact: false })).toBeHidden()
  await skipped.getByText('1 line skipped', { exact: true }).click()
  await expect(skipped.getByText('nn.LocalResponseNorm(2)', { exact: false })).toBeVisible()
  await page.getByTestId('import-skipped-dismiss').click()
  await expect(page.getByTestId('import-skipped')).toHaveCount(0)
})

test('journey 6: field errors link to their field and disappear once fixed', async ({ page }) => {
  await seed(page, [conv('a'), conv('b'), conv('c'), conv('d'), linear('e')])
  await openLayer(page, 'e')
  await page.getByTestId('param-e-out_features').fill('')
  await openLayer(page, 'a')
  await page.getByTestId('param-a-kernel_size').fill('abc')
  await page.keyboard.press('Control+Enter')
  const alert = page.getByTestId('parse-errors')
  await expect(alert).toContainText('2 fields need fixing')
  await expect(page.getByTestId('param-a-kernel_size')).toBeFocused() // Calculate never moves the focus
  await expect(page.getByTestId('layer-errors-a')).toContainText('“abc” is not valid')

  await page.getByTestId('error-link-param-e-out_features').click()
  await expect(page.getByTestId('param-e-out_features')).toBeFocused()
  await expect(page.getByTestId('param-e-out_features')).toBeInViewport()
  await page.keyboard.type('10')
  await expect(alert).toContainText('one field needs fixing')
  await expect(alert).not.toContainText('out_features')
  await page.getByTestId('layer-del-a').click()
  await expect(alert).toHaveCount(0)
})

test('journey 6: dimension errors say where and how to recover', async ({ page }) => {
  await seed(page, [conv('a', { kernel_size: '200' }), linear('b')])
  await expect(page.getByTestId('summary-error')).toHaveText('Stopped at layer 1')
  await expect(page.getByTestId('result-error-a')).toContainText('Reduce kernel_size, or increase padding')
  await openLayer(page, 'b')
  await expect(page.getByTestId('layer-shape-b')).toHaveText('Waiting for layer 1 to be fixed')
  await openLayer(page, 'a')

  await page.getByTestId('param-a-kernel_size').fill('3')
  await page.getByTestId('param-a-groups').fill('2')
  await page.getByTestId('calc-button').click()
  await expect(page.getByTestId('result-error-a')).toContainText('Values that work here: groups = 1')

  // Linear without Flatten is valid. Its advisory shows as soon as the explanation opens.
  await page.getByTestId('param-a-groups').fill('1')
  await page.getByTestId('calc-button').click()
  await expect(page.getByTestId('result-warning-b')).toHaveCount(0)
  await page.getByTestId('result-row-b').click()
  await expect(page.getByTestId('explain-description-b')).toContainText('Fully connected layer')
  await expect(page.getByTestId('result-warning-b')).toBeVisible()
  await expect(page.getByTestId('result-warning-b')).toContainText('add a Flatten layer')
})

test('a Linear head on a sequence is not flagged', async ({ page }) => {
  await seed(page, [])
  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-transformer-full').click()
  await expect(summary(page)).toContainText('10 660 624')
  await page.getByTestId('result-row-generator').click()
  await expect(page.locator('[data-testid^="result-warning-"]')).toHaveCount(0)
})

test('undo never loses work: clear, rebuild, undo, back; delete', async ({ page }) => {
  await seed(page, [conv('a'), linear('b')])
  await revealLayers(page)
  await page.getByTestId('clear-layers').click()
  await add(page, 'lstm')
  const undo = page.getByTestId('undo-reset')
  await expect(undo).toHaveText('Undo clear')
  await undo.click()
  await expect(rows(page)).toHaveCount(2)
  await expect(undo).toHaveText('Back to my edits')
  await undo.click()
  await expect(rows(page)).toHaveCount(1)
  await expect(rows(page).first()).toHaveAttribute('data-layer-type', 'LSTM')

  await rows(page).first().getByRole('button', { name: 'Delete' }).click()
  await expect(page.getByTestId('add-layer')).toBeFocused()
  await expect(undo).toHaveText('Undo delete')
  await undo.click()
  await expect(rows(page)).toHaveCount(1)
})

test('journey 7: a 3-layer MLP with the keyboard only', async ({ page }) => {
  await seed(page, [], ['32', '784'])
  await openInput(page)
  await page.getByTestId('input-dim-1').focus() // starting point; no mouse from here on
  while (!(await page.getByTestId('add-layer').evaluate((e) => e === document.activeElement))) await page.keyboard.press('Tab')
  await page.keyboard.press('Enter')
  for (const [i, size] of ['256', '128', '10'].entries()) {
    await expect(page.getByTestId('add-layer-search')).toBeFocused()
    await page.keyboard.type('linear')
    await page.keyboard.press('Enter')
    const out = field(rows(page).nth(i), 'out_features')
    await expect(out).toBeFocused()
    await page.keyboard.type(size)
    await expect(out).toHaveValue(size)
    if (i < 2) await page.keyboard.press('Shift+Enter')
  }
  await page.keyboard.press('Control+Enter')
  await expect(summary(page)).toHaveText('235 146') // 784·256+256 + 256·128+128 + 128·10+10
  await expect(page.getByTestId('summary-output-shape')).toHaveText('(32, 10)')
})

test('layer search: arrow keys choose, duplicate focuses the copy', async ({ page }) => {
  await seed(page, [conv('a')])
  await revealLayers(page)
  await page.getByTestId('add-layer').click()
  await page.keyboard.type('conv')
  await expect(page.getByRole('option', { selected: true })).toHaveAttribute('data-testid', 'add-Conv2d')
  await page.keyboard.press('ArrowDown')
  const second = (await page.getByRole('option', { selected: true }).getAttribute('data-testid'))!.slice(4)
  expect(second).not.toBe('Conv2d')
  await page.keyboard.press('Enter')
  await expect(rows(page).nth(1)).toHaveAttribute('data-layer-type', second)
  await openLayer(page, 'a')
  await page.getByTestId('layer-dup-a').click()
  await expect(field(rows(page).nth(1), 'out_channels')).toBeFocused()
})

test('journey 8: at 1024 px editing does not move the page and formulas are not cut', async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 })
  await seed(page, [conv('a', { kernel_size: '7', padding: '3' })])
  await page.getByTestId('result-row-a').click()
  await openLayer(page, 'a')
  const f = page.getByTestId('param-a-out_channels')
  const before = await f.boundingBox()
  await f.fill('32')
  await expect(page.getByTestId('dirty-indicator')).toBeVisible()
  expect(await f.boundingBox()).toEqual(before)
  const box = (await page.getByTestId('explain-a').boundingBox())!
  expect(box.x + box.width).toBeLessThanOrEqual(1024)
})

test('results fit at 1024 px with long shapes and all columns visible', async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 800 })
  const dims = ['16', '3', '1024', '1024', ...Array(12).fill('2')]
  await seed(page, [{ id: 'keep', type: 'Identity', params: {} }], dims)
  const panel = page.getByTestId('results-panel')
  const noHorizontalOverflow = () => panel.evaluate((el) => el.scrollWidth <= el.clientWidth)
  const row = page.getByTestId('result-row-keep')
  await expect(row.getByRole('cell').nth(3)).toHaveText(`(${dims.join(', ')})`)
  await expect.poll(noHorizontalOverflow).toBe(true)
  await page.getByTestId('more-columns').click()
  await expect(page.getByRole('columnheader', { name: 'Activations' })).toBeVisible()
  await expect(row.getByRole('cell').last()).toContainText('206 158 430 208')
  await expect.poll(noHorizontalOverflow).toBe(true)
  await row.click()
  await expect(page.getByTestId('explain-keep')).toBeVisible()
  await expect.poll(noHorizontalOverflow).toBe(true)
})
