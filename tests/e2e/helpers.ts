import type { Page } from '@playwright/test'

export async function revealLayers(page: Page) {
  const panel = page.getByTestId('panel-toggle')
  if ((await panel.getAttribute('aria-expanded')) !== 'true') await panel.click()
}

/** Unfold a card of the left panel, if it is folded. */
async function unfold(page: Page, testid: string) {
  await revealLayers(page)
  const toggle = page.getByTestId(testid)
  if ((await toggle.getAttribute('aria-expanded')) !== 'true') await toggle.click()
}
export const openLayer = (page: Page, id: string) => unfold(page, `layer-toggle-${id}`)
export const openInput = (page: Page) => unfold(page, 'input-toggle')
