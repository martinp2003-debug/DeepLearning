import { expect, test } from '@playwright/test'

test.use({ storageState: { cookies: [], origins: [] } })

test('Home comes first, opens a model in 3D, and stays one click away', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByTestId('home')).toBeVisible()
  await expect(page.getByTestId('continue')).toHaveCount(0) // nothing to continue yet
  await expect(page.getByTestId('preset-resnet50')).toContainText('25.6 M')

  await page.getByTestId('preset-resnet50').click()
  await expect(page.getByTestId('home')).toHaveCount(0)
  await expect(page.getByTestId('model-title')).toHaveText('ResNet-50')
  await expect(page.getByTestId('tab-3d')).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByTestId('network3d')).toBeVisible()
  const toggle = page.getByTestId('panel-toggle')
  await expect(page.getByTestId('left-panel')).toBeHidden()
  await expect(toggle).toHaveText('Layers')
  await expect(toggle).toHaveAttribute('aria-expanded', 'false')
  await toggle.click()
  await expect(toggle).toHaveAttribute('aria-expanded', 'true')
  await expect(page.getByTestId('left-panel')).toBeVisible()

  await page.goBack()
  await expect(page.getByTestId('continue')).toContainText('ResNet-50')
  await page.getByTestId('continue').click()
  await page.getByTestId('tab-table').click()

  // A reload stays on the model; a new visit starts Home and offers to continue it.
  await page.reload()
  await expect(page.getByTestId('model-title')).toHaveText('ResNet-50')
  await expect(page.getByTestId('tab-table')).toHaveAttribute('aria-selected', 'true')
  await page.getByTestId('home-link').click()
  await page.reload()
  await expect(page.getByTestId('continue')).toContainText('ResNet-50')
})

test('editing a model marks the title as edited', async ({ page }) => {
  await page.goto('/')
  await page.getByTestId('preset-lenet5').click()
  await expect(page.getByTestId('model-title')).toHaveText('LeNet-5')
  await expect(page.getByText('· edited')).toHaveCount(0)
  await page.getByTestId('panel-toggle').click()
  await page.getByTestId('layer-list').getByRole('button', { name: 'Delete' }).last().click()
  await expect(page.getByText('· edited')).toBeVisible()
})
