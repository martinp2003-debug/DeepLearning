/** Small UI preferences kept in localStorage. Every access tolerates private mode and full storage. */

const PANEL = 'nn-dims:panel'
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

/** The layer panel can be hidden to leave all the room to the 3D view. */
export const readPanel = (): boolean => read(PANEL) !== 'hidden'
export const writePanel = (shown: boolean): void => write(PANEL, shown ? 'shown' : 'hidden')

/** The results tab last chosen, the 3D view by default because it shows the network at a glance. */
export const readTab = (): ResultsTab => (read(TAB) === 'table' ? 'table' : '3d')
export const writeTab = (tab: ResultsTab): void => write(TAB, tab)
