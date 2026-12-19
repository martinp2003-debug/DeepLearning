/** Keep the same accessible name when the sidebar supplies the layer details. */
export function addLayerNumber(label: HTMLElement, index: number): void {
  const full = document.createElement('span')
  full.dataset.layerDetails = ''
  full.append(...label.childNodes)
  label.dataset.numberedLayer = ''
  const name = [...full.childNodes].map((node) => node.textContent).join(' ')
  label.setAttribute('aria-label', name)
  const number = document.createElement('span')
  number.dataset.layerNumber = ''
  number.setAttribute('aria-hidden', 'true')
  number.textContent = `#${index}`
  label.append(full, number)
}
