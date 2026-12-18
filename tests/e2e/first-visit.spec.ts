import { expect, test } from '@playwright/test'

test.use({ storageState: { cookies: [], origins: [] } })

test('a first visit opens the model gallery, then the 3D view of the chosen model', async ({ page }) => {
  await page.goto('/')
  const gallery = page.getByTestId('model-gallery')
  await expect(gallery).toBeVisible()
  await expect(gallery.getByRole('heading', { name: 'Choose a model to start' })).toBeVisible()
  await expect(page.getByTestId('preset-reference-cnn')).toHaveAttribute('aria-current', 'true')
  await expect(page.getByTestId('preset-resnet50')).toContainText('25.6 M')

  await page.getByTestId('preset-resnet50').click()
  await expect(gallery).toHaveCount(0)
  await expect(page.getByTestId('model-title')).toHaveText('ResNet-50')
  await expect(page.getByTestId('tab-3d')).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByTestId('network3d')).toBeVisible()

  // A returning visitor keeps their tab and gets the plain gallery title.
  await page.getByTestId('tab-table').click()
  await page.reload()
  await expect(page.getByTestId('model-gallery')).toHaveCount(0)
  await expect(page.getByTestId('tab-table')).toHaveAttribute('aria-selected', 'true')
  await page.getByTestId('presets-menu').click()
  await expect(page.getByRole('heading', { name: 'Models' })).toBeVisible()
})

test('editing a model marks the title as edited', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('preset-lenet5').click()
  await expect(page.getByTestId('model-title')).toHaveText('LeNet-5')
  await expect(page.getByText('· edited')).toHaveCount(0)
  await page.getByTestId('layer-list').getByRole('button', { name: 'Delete' }).last().click()
  await expect(page.getByText('· edited')).toBeVisible()
})
