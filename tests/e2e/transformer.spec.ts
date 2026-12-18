import { expect, test } from '@playwright/test'

test('full Transformer preset: output shape, total, and its inside view', async ({ page }) => {
  await page.goto('/#/model')
  await page.getByTestId('home-link').click()
  await page.getByTestId('preset-transformer-full').click()
  await page.getByTestId('calc-button').click()

  await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 48, 10000)')
  await expect(page.getByTestId('summary-total-params')).toContainText('10 660 624')
  await expect(page.getByTestId('summary-error')).toHaveCount(0)

  await page.getByTestId('inside-open-transformer').click()
  const dialog = page.getByTestId('inside-view')
  await expect(dialog).toBeVisible()
  await expect(dialog).toContainText('Encoder')
  await expect(dialog).toContainText('Decoder')
})
