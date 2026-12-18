/** Small UI preferences kept in localStorage. Every access tolerates private mode and full storage. */

const GALLERY_SEEN = 'nn-dims:gallery'
const TAB = 'nn-dims:tab'

export type ResultsTab = '3d' | 'table'

function read(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

function write(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    /* private mode or quota: the preference is simply not remembered */
  }
}

/** True until the model gallery has been closed once in this browser. */
export const isFirstGalleryVisit = (): boolean => read(GALLERY_SEEN) === null
export const markGallerySeen = (): void => write(GALLERY_SEEN, '1')

/** The results tab last chosen, the 3D view by default because it shows the network at a glance. */
export const readTab = (): ResultsTab => (read(TAB) === 'table' ? 'table' : '3d')
export const writeTab = (tab: ResultsTab): void => write(TAB, tab)
