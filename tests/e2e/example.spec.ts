import { expect, test } from '@playwright/test'

test.beforeEach(async ({ page }) => {
  await page.goto('/')
  await page.evaluate(() => localStorage.clear())
  await page.reload()
})

test('the Example button follows a concrete input through the reference CNN', async ({ page }) => {
  await page.getByTestId('presets-menu').click()
  await page.getByTestId('preset-reference-cnn').click()
  await page.getByTestId('example-button').click()
  const dialog = page.getByTestId('example-dialog')
  await expect(dialog).toBeVisible()
  await expect(dialog).toContainText('Is it a cat?')
  await expect(page.getByTestId('example-step').first()).toContainText('(16, 64, 128, 128)')
  await expect(dialog).toContainText('(16, 3136)')
  await expect(page.getByTestId('example-modified')).toHaveCount(0)
})

test('no Example button when the network matches no example', async ({ page }) => {
  await page.getByTestId('presets-menu').click()
  await page.getByTestId('preset-reference-cnn').click()
  await page.getByTestId('clear-layers').click()
  await expect(page.getByTestId('example-button')).toHaveCount(0)
})
