import { STORAGE_KEY, deserializeState, serializeState, type ExtensionState, type PersistedState } from './state'

function hasChromeStorage(): boolean {
  return typeof chrome !== 'undefined' && !!chrome.storage?.local
}

export async function loadPersistedState(): Promise<PersistedState | null> {
  try {
    if (hasChromeStorage()) {
      const bag = await chrome.storage.local.get(STORAGE_KEY)
      return deserializeState(bag[STORAGE_KEY])
    }
    const raw = localStorage.getItem(STORAGE_KEY)
    return raw ? deserializeState(JSON.parse(raw)) : null
  } catch {
    return null
  }
}

export async function savePersistedState(state: ExtensionState): Promise<void> {
  const payload = serializeState(state)
  try {
    if (hasChromeStorage()) {
      await chrome.storage.local.set({ [STORAGE_KEY]: payload })
      return
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload))
  } catch {
    // Ignore quota or restricted storage failures.
  }
}
