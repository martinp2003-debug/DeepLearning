import { useSyncExternalStore } from 'react'

/** Two screens, kept in the URL hash: Back works, a reload stays put, and GitHub Pages needs no rewrite rule. */
export type Route = 'home' | 'model'

const MODEL = '#/model'
const read = (): Route => (window.location.hash === MODEL ? 'model' : 'home')
const subscribe = (notify: () => void) => {
  window.addEventListener('hashchange', notify)
  return () => window.removeEventListener('hashchange', notify)
}

export const useRoute = (): Route => useSyncExternalStore(subscribe, read)
export const navigate = (to: Route): void => { window.location.hash = to === 'model' ? MODEL : '#/' }
