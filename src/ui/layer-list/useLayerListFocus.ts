import type { DraftLayer, Action } from '../draft/types'
import { type Dispatch, useState, useRef, useEffect, useCallback, type KeyboardEvent } from 'react'
import { newId } from '../draft/conversion'

/** Focus a field and select its content, so typing replaces the default value. */
function focusField(el: HTMLElement | null | undefined) {
  if (!el) return
  el.focus()
  if (el instanceof HTMLInputElement && el.type === 'text') el.select()
  el.closest('[data-layer-type]')?.scrollIntoView({ block: 'nearest' })
}

const byTestId = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${CSS.escape(id)}"]`)

/** First field of a layer card, or its type menu for layers without parameters. */
const firstField = (id: string) =>
  byTestId(`layer-row-${id}`)?.querySelector<HTMLElement>('input.field, select.field[id]') ?? byTestId(`layer-type-${id}`)

/** Adding, duplicating and removing layers, with the focus that follows. `onOpen` unfolds the card that gets it. */
export function useLayerListFocus(layers: DraftLayer[], dispatch: Dispatch<Action>, onOpen: (id: string) => void) {
  const [adding, setAdding] = useState(false)
  const added = useRef<string | null>(null)
  /** Looks up the element to focus once React has updated the list. */
  const pendingFocus = useRef<(() => HTMLElement | null) | null>(null)
  useEffect(() => {
    const el = pendingFocus.current?.()
    pendingFocus.current = null
    focusField(el)
  }, [layers])

  const ids = useRef<string[]>([])
  ids.current = layers.map((l) => l.id)
  const duplicate = useCallback(
    (id: string) => {
      const copy = newId()
      pendingFocus.current = () => firstField(copy)
      dispatch({ type: 'duplicateLayer', id, newId: copy })
      onOpen(copy)
    },
    [dispatch, onOpen],
  )
  const remove = useCallback(
    (id: string) => {
      const i = ids.current.indexOf(id)
      const neighbour = ids.current[i + 1] ?? ids.current[i - 1]
      pendingFocus.current = () => byTestId(neighbour ? `layer-del-${neighbour}` : 'add-layer')
      dispatch({ type: 'removeLayer', id })
    },
    [dispatch],
  )

  // Shift+Enter in a layer field: add the next layer without leaving the keyboard.
  const onKeyDown = (e: KeyboardEvent<HTMLElement>) => {
    if (e.key !== 'Enter' || !e.shiftKey || e.metaKey || e.ctrlKey || !(e.target instanceof HTMLInputElement) || adding) return
    e.preventDefault()
    openAdd()
  }
  const openAdd = () => {
    added.current = null
    setAdding(true)
  }
  const finalFocus = () => {
    // The new row exists by now: the dialog closes in the same update that adds it.
    if (!added.current) return byTestId('add-layer')
    const id = added.current
    requestAnimationFrame(() => focusField(firstField(id)))
    return firstField(id)
  }
  const add = (type: string) => {
    added.current = newId()
    dispatch({ type: 'addLayer', layerType: type, id: added.current })
    onOpen(added.current)
    setAdding(false)
  }
  return { adding, setAdding, duplicate, remove, onKeyDown, openAdd, finalFocus, add }
}

export type LayerListActions = ReturnType<typeof useLayerListFocus>
