import { useEffect, useReducer, useState } from 'react'
import { presets } from '@/presets'
import { TooltipProvider } from '@/components/ui/tooltip'
import { draftFromArchitecture, hasSavedNetwork, initState, reducer, saveState } from '@/ui/draft'
import { Editor } from '@/ui/Editor'
import { INPUT_CARD } from '@/ui/layer-list/useEditorNavigation'
import { Home } from '@/ui/gallery/Home'
import { navigate, useRoute } from '@/ui/route'
import { useTheme } from '@/ui/theme'

export default function App() {
  const route = useRoute()
  const [state, dispatch] = useReducer(reducer, undefined, initState)
  const [theme, toggleTheme] = useTheme()
  const [saved] = useState(hasSavedNetwork)
  /** A network was opened in this session, so Home can offer to continue it. */
  const [opened, setOpened] = useState(route === 'model')
  const [initialOpenId, setInitialOpenId] = useState<string | null>(null)

  // Debounced autosave. Looking at Home is not a network worth saving.
  useEffect(() => {
    if (route !== 'model') return
    const t = window.setTimeout(() => saveState(state), 400)
    return () => window.clearTimeout(t)
  }, [state.draft, state.dtype, route]) // eslint-disable-line react-hooks/exhaustive-deps

  const enter = (openId: string | null = null) => {
    setInitialOpenId(openId)
    setOpened(true)
    navigate('model')
  }

  return (
    <TooltipProvider delay={300}>
      {route === 'home' ? (
        <Home
          theme={theme}
          onToggleTheme={toggleTheme}
          current={saved || opened ? state : null}
          onContinue={() => enter()}
          onPick={(id) => {
            const p = presets.find((x) => x.id === id)
            if (!p) return
            dispatch({ type: 'load', draft: draftFromArchitecture(p.architecture), calculate: true })
            enter()
          }}
          onCreate={(input, custom) => {
            dispatch({ type: 'create', input })
            enter(custom ? INPUT_CARD : null)
          }}
        />
      ) : (
        <Editor
          state={state}
          dispatch={dispatch}
          theme={theme}
          onToggleTheme={toggleTheme}
          initialOpenId={initialOpenId}
          onHome={() => {
            saveState(state) // do not wait for the debounce
            navigate('home')
          }}
        />
      )}
    </TooltipProvider>
  )
}
