import { mkdtempSync, mkdirSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { chromium, expect, test, type BrowserContext } from '@playwright/test'

const EXTENSION_DIR = path.resolve(import.meta.dirname, '../../extension/dist')
const SCREENSHOT_DIR = '/tmp/nn-dims-extension'

async function launchExtension(colorScheme: 'light' | 'dark' = 'light'): Promise<{
  context: BrowserContext
  extensionId: string
  userDataDir: string
}> {
  const userDataDir = mkdtempSync(path.join(os.tmpdir(), 'nn-dims-ext-profile-'))
  const context = await chromium.launchPersistentContext(userDataDir, {
    channel: 'chromium',
    headless: true,
    colorScheme,
    viewport: { width: 390, height: 840 },
    args: [
      `--disable-extensions-except=${EXTENSION_DIR}`,
      `--load-extension=${EXTENSION_DIR}`,
    ],
  })

  let [sw] = context.serviceWorkers()
  if (!sw) sw = await context.waitForEvent('serviceworker', { timeout: 10_000 })
  const extensionId = new URL(sw.url()).host
  return { context, extensionId, userDataDir }
}

test('loads side panel, computes Reference CNN, preserves focus while typing, and restores state on reload', async () => {
  mkdirSync(SCREENSHOT_DIR, { recursive: true })
  const { context, extensionId, userDataDir } = await launchExtension('light')
  const errors: string[] = []

  try {
    const page = await context.newPage()
    page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`))
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(`console.error: ${msg.text()}`)
    })

    await page.goto(`chrome-extension://${extensionId}/sidepanel.html`)
    await expect(page.getByTestId('sidepanel-root')).toBeVisible()

    // Ensure Excalifont loads without CSP issues and there is no horizontal overflow at 390px
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    expect(overflow).toBeLessThanOrEqual(0)

    // Load Reference CNN preset explicitly and click Calculate
    await page.getByTestId('presets-button').click()
    await expect(page.getByTestId('presets-sheet')).toBeVisible()
    await page.getByTestId('preset-reference-cnn').click()
    await page.getByTestId('calc-button').click()

    await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 10)')
    await expect(page.getByTestId('summary-total-params')).toContainText('1 676 602')
    await expect(page.getByTestId('summary-weights-memory')).toContainText('6.71 MB FP32')
    // Exact value stays available on hover
    await expect(page.getByTestId('summary-weights-memory')).toHaveAttribute('title', /6\.706408 MB \(6 706 408 bytes\)/)
    await expect(page.getByTestId('layer-params-c1')).toContainText('params')
    await expect(page.getByTestId('layer-output-f')).toContainText('(16, 3136)')

    // Capture calm default light screenshot
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'light.png') })

    // Progressive disclosure: Memory details + Training + per-layer Details
    await expect(page.getByTestId('memory-details-panel')).toHaveCount(0)
    await expect(page.getByTestId('training-panel')).toHaveCount(0)

    await page.getByTestId('memory-details-toggle').click()
    await expect(page.getByTestId('memory-weights-mib')).toContainText('6.396 MiB')

    await page.getByTestId('training-toggle').click()
    await expect(page.getByTestId('training-panel')).toBeVisible()
    await expect(page.getByTestId('training-gradients')).toContainText('6.71 MB')

    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'light-training.png') })

    await page.getByTestId('memory-details-toggle').click()
    await page.getByTestId('training-toggle').click()

    await page.getByTestId('layer-details-toggle-c1').click()
    await expect(page.getByTestId('layer-details-c1')).toContainText('9 408 weights + 64 biases')
    await expect(page.getByTestId('layer-details-c1')).toContainText('Formulas')
    await page.getByTestId('layer-details-toggle-c1').click()

    // Typing in a field: empty allowed, focus stays, nothing recomputes until Calculate
    const outFeatures = page.getByTestId('param-l2-out_features')
    await outFeatures.click()
    await outFeatures.fill('')
    await expect(outFeatures).toBeFocused()
    await expect(outFeatures).toHaveValue('')
    await expect(page.getByTestId('dirty-indicator')).toBeVisible()
    await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 10)')

    await outFeatures.type('20')
    await expect(outFeatures).toBeFocused()
    await expect(outFeatures).toHaveValue('20')
    // Still shows previous result until Calculate is pressed
    await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 10)')

    await page.getByTestId('calc-button').click()
    await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 20)')
    await expect(page.getByTestId('dirty-indicator')).toHaveCount(0)

    // Save model under a name and wait briefly for debounced chrome.storage.local autosave
    await page.getByTestId('models-button').click()
    await page.getByTestId('save-model-name').fill('My Paper CNN')
    await page.getByTestId('save-model-submit').click()
    await expect(page.getByTestId('active-model-name')).toContainText('My Paper CNN')
    await page.keyboard.press('Escape')

    // Give debounced autosave (250ms) time to commit to chrome.storage.local
    await page.waitForTimeout(400)

    // Reload -> state and saved models are restored
    await page.reload()
    await expect(page.getByTestId('param-l2-out_features')).toHaveValue('20')
    await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 20)')
    await expect(page.getByTestId('active-model-name')).toContainText('My Paper CNN')

    // Error shown directly on the faulty layer row
    await page.getByTestId('input-dim-1').fill('1')
    await page.getByTestId('param-c1-groups').fill('4')
    await page.getByTestId('calc-button').click()
    await expect(page.getByTestId('layer-error-c1')).toBeVisible()

    // PyTorch paste replaces the previously selected framework.
    await page.getByTestId('framework-keras').click()
    await page.getByTestId('io-button').click()
    await page.getByTestId('io-pytorch').click()
    await page.getByTestId('import-pytorch-text').fill(
      '# input: (3, 7, 8)\nnn.Sequential(nn.RNN(8, 12, batch_first=True))',
    )
    await page.getByTestId('import-pytorch-analyze').click()
    await expect(page.getByTestId('import-pytorch-report')).toContainText('1 layer recognized')
    await page.getByTestId('import-pytorch-apply').click()
    await expect(page.getByTestId('framework-pytorch')).toHaveAttribute('aria-checked', 'true')
    await expect(page.getByTestId('summary-output-shape')).toContainText('(3, 7, 12)')
    await expect(page.getByTestId('summary-total-params')).toContainText('264')

    expect(errors).toEqual([])
  } finally {
    await context.close()
    rmSync(userDataDir, { recursive: true, force: true })
  }
})

test('follows system dark color scheme and renders cleanly', async () => {
  mkdirSync(SCREENSHOT_DIR, { recursive: true })
  const { context, extensionId, userDataDir } = await launchExtension('dark')

  try {
    const page = await context.newPage()
    await page.goto(`chrome-extension://${extensionId}/sidepanel.html`)
    await expect(page.getByTestId('sidepanel-root')).toBeVisible()
    await expect(page.locator('html')).toHaveClass(/dark/)
    await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 10)')
    await expect(page.getByTestId('summary-weights-memory')).toContainText('6.71 MB FP32')

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    expect(overflow).toBeLessThanOrEqual(0)

    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'dark.png') })
  } finally {
    await context.close()
    rmSync(userDataDir, { recursive: true, force: true })
  }
})

const FIX_DIR = '/tmp/nn-dims-fix-ext'

async function loadPreset(page: import('@playwright/test').Page, id: string) {
  await page.getByTestId('presets-button').click()
  await page.getByTestId(`preset-${id}`).click()
  await page.getByTestId('calc-button').click()
}

for (const scheme of ['light', 'dark'] as const) {
  test(`review fixes: warnings, frozen weights, clean LaTeX, picker, wide inputs (${scheme})`, async () => {
    mkdirSync(FIX_DIR, { recursive: true })
    const { context, extensionId, userDataDir } = await launchExtension(scheme)
    try {
      const page = await context.newPage()
      await page.goto(`chrome-extension://${extensionId}/sidepanel.html`)
      await expect(page.getByTestId('sidepanel-root')).toBeVisible()

      // P0-7: removing Flatten surfaces the engine warning directly on the layer card
      await loadPreset(page, 'reference-cnn')
      await page.getByTestId('layer-del-f').click()
      await page.getByTestId('calc-button').click()
      const warning = page.locator('[data-testid^="layer-warnings-"]').first()
      await expect(warning).toBeVisible()
      await expect(warning).toContainText(/flatten/i)
      await page.screenshot({ path: path.join(FIX_DIR, `missing-flatten-${scheme}.png`), fullPage: true })

      // P0-7: BiLSTM formulas contain no raw LaTeX
      await loadPreset(page, 'bilstm')
      await page.locator('[data-testid^="layer-details-toggle-"]').nth(1).click()
      const details = page.locator('[data-testid^="layer-details-"]:not([data-testid^="layer-details-toggle"])').first()
      await expect(details).toContainText('Formulas')
      const text = (await details.innerText()) ?? ''
      expect(text).not.toMatch(/\\|mathbb|_\{|H_\{/)
      await page.screenshot({ path: path.join(FIX_DIR, `bilstm-formulas-${scheme}.png`), fullPage: true })

      // P0-3 + P1-8 + P1-10: ControlNet frozen weights are not "buf"
      await loadPreset(page, 'controlnet-sd15')
      await page.getByTestId('memory-details-toggle').click()
      await expect(page.getByTestId('summary-non-trainable')).toContainText('frozen')
      await expect(page.getByTestId('memory-details-panel')).toContainText('frozen')
      await expect(page.getByTestId('memory-details-panel')).not.toContainText(/859 520 964 buf/)
      await expect(page.getByTestId('memory-weights-mib')).not.toContainText(/\.\d{3,}\s*MB/)
      const hint = page.getByTestId('param-controlnet-hint_channels')
      const box = await hint.boundingBox()
      const sv = await hint.evaluate((el) => el.scrollWidth - el.clientWidth)
      expect(sv).toBeLessThanOrEqual(0)
      expect(box!.width).toBeGreaterThan(130)
      await page.screenshot({ path: path.join(FIX_DIR, `controlnet-frozen-${scheme}.png`), fullPage: true })

      // P1-5: Conv2d leads the Convolution group; vision / generative sections exist
      await page.getByTestId('add-layer').click()
      const options = page.locator('[data-testid^="add-"][role="option"]')
      await expect(options.first()).toHaveAttribute('data-testid', /add-/)
      const ids = await options.evaluateAll((els) => els.map((e) => e.getAttribute('data-testid')))
      expect(ids.indexOf('add-Conv2d')).toBeLessThan(3)
      expect(ids.indexOf('add-Conv2d')).toBeLessThan(ids.indexOf('add-Bottleneck'))
      await expect(page.getByTestId('add-layer-sheet')).toContainText('Vision blocks')
      await expect(page.getByTestId('add-layer-sheet')).toContainText('Generative & diffusion')
      await page.screenshot({ path: path.join(FIX_DIR, `add-layer-${scheme}.png`) })
    } finally {
      await context.close()
      rmSync(userDataDir, { recursive: true, force: true })
    }
  })
}
