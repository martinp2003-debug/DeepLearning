import { expect, test } from '@playwright/test'

test('presets menu: generative groups, DCGAN generator computes to 3×64×64', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('presets-menu').click()
  for (const name of ['Classification', 'Generative · auto-encoders', 'Generative · GANs', 'Generative · diffusion'])
    await expect(page.getByRole('group', { name })).toBeAttached()
  await expect(page.getByRole('group', { name: 'Generative · GANs' }).getByTestId('preset-dcgan-generator')).toBeAttached()

  await page.getByTestId('preset-dcgan-generator').click()
  await page.getByTestId('calc-button').click()
  await expect(page.getByTestId('summary-output-shape')).toContainText('(16, 3, 64, 64)')
  await expect(page.getByTestId('summary-total-params')).toContainText('3 576 704')
  await expect(page.getByTestId('summary-error')).toHaveCount(0)
})
