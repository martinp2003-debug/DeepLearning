import { readFileSync } from 'node:fs'
import { expect, test, type Page } from '@playwright/test'
import { openInput, openLayer, revealLayers } from './helpers'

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
  await page.goto('/#/model')
}

const total = (page: Page) => page.getByTestId('result-row-c1').locator('td').nth(4)

test('default results disclose memory, extra columns and tensors on request', async ({ page }) => {
  await seed(page)
  await expect(page.getByTestId('summary-model-memory')).toHaveCount(0)
  await expect(page.getByRole('columnheader', { name: 'Activations' })).toHaveCount(0)
  await page.getByTestId('more-columns').click()
  await expect(page.getByRole('columnheader', { name: 'Activations' })).toBeVisible()
  await page.getByTestId('more-columns').click()
  await expect(page.getByRole('columnheader', { name: 'Activations' })).toHaveCount(0)

  await page.getByTestId('summary-memory-wrap').click()
  await expect(page.getByTestId('memory-table')).toBeVisible()
  await expect(page.getByTestId('summary-activation-memory')).toContainText('102.77 MB · 98.01 MiB')
  await page.getByTestId('dtype-select').selectOption('fp16')
  await expect(page.getByTestId('summary-activation-memory')).toContainText('51.38 MB · 49 MiB')
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('memory-popover')).toHaveCount(0)
  await page.getByTestId('result-row-c1').click()
  await expect(page.getByTestId('param-groups-c1')).toBeHidden()
  await page.getByText('Parameter tensors', { exact: true }).click()
  await expect(page.getByTestId('param-groups-c1')).toBeVisible()
})

test('Memory shows training terms, Adam state and mixed precision only inside the panel', async ({ page }) => {
  await page.goto('/#/model')
  await expect(page.getByTestId('memory-popover')).toHaveCount(0)
  await page.getByTestId('summary-memory-wrap').click()
  await expect(page.getByTestId('memory-total')).toContainText('104.19 MB')
  await expect(page.getByTestId('memory-gradients')).toHaveCount(0)
  await page.getByRole('combobox', { name: 'Mode', exact: true }).selectOption('training')
  await page.getByRole('combobox', { name: 'Optimizer', exact: true }).selectOption('adam')
  await expect(page.getByTestId('summary-model-memory')).toContainText('6.71 MB')
  await expect(page.getByTestId('memory-gradients')).toContainText('6.71 MB')
  await expect(page.getByTestId('memory-optimizer-state')).toContainText('13.41 MB')
  await expect(page.getByTestId('memory-total')).toContainText('121.17 MB')
  await page.getByRole('combobox', { name: 'Precision', exact: true }).selectOption('mixed-fp16')
  await expect(page.getByTestId('summary-model-memory')).toContainText('3.35 MB')
  await expect(page.getByTestId('memory-master')).toContainText('6.71 MB')
  await expect(page.getByTestId('memory-optimizer-state')).toContainText('13.41 MB')
  await expect(page.getByTestId('memory-total')).toContainText('77.35 MB')
  await expect(page.getByTestId('memory-popover').locator('.katex').first()).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('memory-popover')).toHaveCount(0)
})

test('JSON import preserves punctuation in layer IDs when navigating errors', async ({ page }) => {
  await page.goto('/#/model')
  await page.getByTestId('file-menu').click()
  await page.getByTestId('import-json-item').click()
  const id = 'conv "first"'
  await page.getByTestId('import-json-text').fill(JSON.stringify({
    version: 1, framework: 'pytorch', input: [1, 3], layers: [{ id, type: 'Conv2d', params: {} }],
  }))
  await page.getByTestId('import-json-apply').click()
  await page.getByTestId('calc-button').click()
  await expect(page.getByTestId(`result-error-${id}`)).toBeVisible()
  await page.getByTestId('summary-error').click()
  await expect(page.getByTestId(`layer-row-${id}`)).toHaveClass(/ring-2/)
})

test('typing keeps focus and caret, does not compute until Ctrl+Enter', async ({ page }) => {
  await seed(page)
  await openLayer(page, 'c1')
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
  await openLayer(page, 'c1')
  const field = page.getByTestId('param-c1-out_channels')
  await field.fill('')
  await expect(field).toHaveValue('')
  await expect(field).toBeFocused()
  await expect(total(page)).toHaveText('9 472')
  await page.getByTestId('panel-toggle').click()
  await expect(page.getByTestId('left-panel')).toBeHidden()
  await page.getByTestId('calc-button').click()
  await expect(page.getByTestId('left-panel')).toBeVisible()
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
  await openLayer(page, 'c1')
  await page.getByTestId('param-c1-out_channels').fill('77')
  await page.waitForTimeout(600) // debounce 400 ms
  await page.reload()
  await openLayer(page, 'c1')
  await expect(page.getByTestId('param-c1-out_channels')).toHaveValue('77')
})

test('layers: add, duplicate, move with Alt+ArrowDown, delete', async ({ page }) => {
  await seed(page)
  const rows = page.locator('[data-testid^="layer-row-"]')
  await expect(rows).toHaveCount(2)
  await openLayer(page, 'c1')
  await page.getByTestId('layer-dup-c1').click()
  await expect(rows).toHaveCount(3)
  await openLayer(page, 'c1')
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
  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-transformer-full').click()
  await page.getByTestId('tab-3d').click()
  const labels = page.locator('[data-testid^="label3d-"]')
  await expect(labels).toHaveCount(7) // input + 4 layers + loss + target
  for (const l of await labels.all()) await expect(l).toBeVisible()
})

const CNN_CODE = `# input: (16, 3, 128, 128)
model = nn.Sequential(
    nn.Conv2d(3, 64, kernel_size=7, padding=3),
    nn.MaxPool2d(2),
    nn.Conv2d(64, 32, 5),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 16, 3),
    nn.MaxPool2d(2),
    MyBlock(16),
    nn.Flatten(),
    nn.Linear(16 * 14 * 14, 512),
    nn.Linear(512, 10),
)`

test('PyTorch import: lists unsupported lines, applies, calculates', async ({ page }) => {
  await seed(page)
  await page.getByTestId('file-menu').click()
  await page.getByTestId('import-pytorch-item').click()
  await page.getByTestId('import-pytorch-text').fill(CNN_CODE)
  await page.getByTestId('import-pytorch-analyze').click()
  await expect(page.getByTestId('import-pytorch-report')).toContainText('9 layers recognized')
  await expect(page.getByTestId('import-pytorch-unsupported')).toContainText('line 9')
  await expect(page.getByTestId('import-pytorch-unsupported')).toContainText('MyBlock')
  await page.getByTestId('import-pytorch-apply').click()
  await expect(page.getByTestId('import-pytorch-dialog')).toHaveCount(0)
  await expect(page.locator('[data-testid^="layer-row-"]')).toHaveCount(9)
  await openInput(page)
  await expect(page.getByTestId('input-dim-3')).toHaveValue('128')
  await expect(page.getByTestId('summary-total-params')).toHaveText('1 676 602')
  await expect(page.getByTestId('dirty-indicator')).toHaveCount(0)
})

test('PyTorch import follows LeNet forward and calculates both uses of its pool', async ({ page }) => {
  await seed(page)
  await page.getByTestId('file-menu').click()
  await page.getByTestId('import-pytorch-item').click()
  await page.getByTestId('import-pytorch-text').fill(readFileSync('tests/fixtures/lenet.py', 'utf8'))
  await page.getByTestId('import-pytorch-analyze').click()
  await expect(page.getByTestId('import-pytorch-report')).toContainText('12 layers recognized')
  await expect(page.getByTestId('import-pytorch-unsupported')).toHaveCount(0)
  await page.getByTestId('import-pytorch-apply').click()
  await revealLayers(page)
  await expect(page.getByTestId('layer-row-pool')).toBeVisible()
  await expect(page.getByTestId('layer-row-pool_2')).toBeVisible()
  await expect(page.getByTestId('summary-total-params')).toHaveText('61 706')
  await expect(page.getByTestId('summary-output-shape')).toHaveText('(1, 10)')
})

test('PyTorch paste switches the active framework and checks imported input sizes', async ({ page }) => {
  await seed(page)
  await page.getByTestId('framework-keras').click()
  await page.getByTestId('file-menu').click()
  await page.getByTestId('import-pytorch-item').click()
  await page.getByTestId('import-pytorch-text').fill('# input: (3, 7, 8)\nmodel = nn.Sequential(nn.RNN(8, 12, batch_first=True))')
  await page.getByTestId('import-pytorch-analyze').click()
  await page.getByTestId('import-pytorch-apply').click()
  await expect(page.getByTestId('framework-pytorch')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('summary-total-params')).toHaveText('264')

  await openInput(page)
  await page.getByTestId('input-dim-2').fill('9')
  await page.getByTestId('calc-button').click()
  await expect(page.getByText('Declared input_size = 8', { exact: false }).first()).toBeVisible()
})

test('an unverified PyTorch forward stays marked as partial after reload', async ({ page }) => {
  await seed(page)
  await page.getByTestId('file-menu').click()
  await page.getByTestId('import-pytorch-item').click()
  await page.getByTestId('import-pytorch-text').fill(`# input: (2, 8)
class Net(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(8, 8)
    def forward(self, x):
        return self.fc(x) + x`)
  await page.getByTestId('import-pytorch-analyze').click()
  await expect(page.getByTestId('import-pytorch-report')).toContainText('Partial preview')
  await page.getByTestId('import-pytorch-apply').click()
  await expect(page.getByTestId('pytorch-import-notes')).toContainText('Forward execution is unverified')
  await expect.poll(() => page.evaluate(() => localStorage.getItem('nn-dims:v1'))).toContain('Forward execution is unverified')
  await page.reload()
  await expect(page.getByTestId('pytorch-import-notes')).toContainText('Forward execution is unverified')
})

test('JSON import: invalid JSON shows an error, a valid export round-trips', async ({ page }) => {
  await seed(page)
  await page.getByTestId('file-menu').click()
  await page.getByTestId('import-json-item').click()
  await page.getByTestId('import-json-text').fill('{ not json')
  await page.getByTestId('import-json-apply').click()
  await expect(page.getByTestId('import-json-errors')).toBeVisible()
  const json = JSON.stringify({ version: 1, framework: 'pytorch', input: [8, 100], layers: [{ id: 'e', type: 'Embedding', params: { num_embeddings: 1000, embedding_dim: 32 } }] })
  await page.getByTestId('import-json-text').fill(json)
  await page.getByTestId('import-json-apply').click()
  await expect(page.getByTestId('import-json-dialog')).toHaveCount(0)
  await expect(page.getByTestId('summary-output-shape')).toHaveText('(8, 100, 32)')
  await openInput(page)
  // Input dims are labelled for token ids, not channels.
  await expect(page.locator('label[for="input-dim-1"]')).toHaveText('L')
})

test('"?" opens the keyboard shortcuts, but not while typing in a field', async ({ page }) => {
  await seed(page)
  await openLayer(page, 'c1')
  await page.getByTestId('param-c1-out_channels').focus()
  await page.keyboard.press('?')
  await expect(page.getByTestId('shortcuts-popover')).toHaveCount(0)
  await page.getByTestId('param-c1-out_channels').blur()
  await page.keyboard.press('?')
  await expect(page.getByTestId('shortcuts-popover')).toBeVisible()
  await expect(page.getByTestId('shortcuts-popover')).toContainText('Calculate')
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('shortcuts-popover')).toHaveCount(0)
})

test('reset restores the loaded preset, clear removes all layers, undo reverts', async ({ page }) => {
  await page.goto('/#/model')
  await page.evaluate(() => localStorage.removeItem('nn-dims:v1')) // forget the saved network, keep the returning-visitor flags
  await page.reload()
  const params = page.getByTestId('summary-total-params')
  await expect(params).toContainText('1 676 602')
  await revealLayers(page)
  await page.getByTestId('clear-layers').click()
  await expect(page.getByTestId('layer-count')).toHaveText('0 layers')
  await page.getByTestId('undo-reset').click()
  await expect(page.getByTestId('layer-count')).toHaveText('9 layers')
  await page.getByTestId('reset-architecture').click()
  await expect(params).toContainText('1 676 602')
})
