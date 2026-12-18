import { useCallback, useEffect, useState } from 'react'

export type ThemeMode = 'system' | 'light' | 'dark'
export type ResolvedTheme = 'light' | 'dark'

const THEME_KEY = 'nn-dims-extension:theme'

function systemTheme(): ResolvedTheme {
  return typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

function hasChromeStorage(): boolean {
  return typeof chrome !== 'undefined' && !!chrome.storage?.local
}

async function readStoredMode(): Promise<ThemeMode> {
  try {
    if (hasChromeStorage()) {
      const bag = await chrome.storage.local.get(THEME_KEY)
      const v = bag[THEME_KEY]
      if (v === 'light' || v === 'dark' || v === 'system') return v
      return 'system'
    }
    const v = localStorage.getItem(THEME_KEY)
    if (v === 'light' || v === 'dark' || v === 'system') return v
  } catch {
    /* ignore */
  }
  return 'system'
}

async function writeStoredMode(mode: ThemeMode): Promise<void> {
  try {
    if (hasChromeStorage()) {
      await chrome.storage.local.set({ [THEME_KEY]: mode })
      return
    }
    localStorage.setItem(THEME_KEY, mode)
  } catch {
    /* ignore */
  }
}

/**
 * Follows system prefers-color-scheme by default, while allowing a manual toggle override.
 */
export function useExtensionTheme(): { resolved: ResolvedTheme; mode: ThemeMode; toggle: () => void } {
  const [mode, setMode] = useState<ThemeMode>('system')
  const [sys, setSys] = useState<ResolvedTheme>(systemTheme)

  useEffect(() => {
    let alive = true
    void readStoredMode().then((m) => {
      if (alive) setMode(m)
    })
    const mql = matchMedia('(prefers-color-scheme: dark)')
    const onChange = (e: MediaQueryListEvent) => setSys(e.matches ? 'dark' : 'light')
    mql.addEventListener('change', onChange)
    return () => {
      alive = false
      mql.removeEventListener('change', onChange)
    }
  }, [])

  const resolved: ResolvedTheme = mode === 'system' ? sys : mode

  useEffect(() => {
    document.documentElement.classList.toggle('dark', resolved === 'dark')
  }, [resolved])

  const toggle = useCallback(() => {
    setMode((prev) => {
      const current = prev === 'system' ? sys : prev
      const next: ThemeMode = current === 'dark' ? 'light' : 'dark'
      void writeStoredMode(next)
      return next
    })
  }, [sys])

  return { resolved, mode, toggle }
}
