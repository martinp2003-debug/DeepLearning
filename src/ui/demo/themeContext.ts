import { createContext, useContext } from 'react'
import type { Theme } from '@/ui/theme'

/** Canvases cannot read CSS variables: the demo visuals get the theme from here. */
export const DemoTheme = createContext<Theme>('light')
export const useDemoTheme = (): Theme => useContext(DemoTheme)
