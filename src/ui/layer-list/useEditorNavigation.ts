import { useEffect, useRef } from 'react'
import { flushSync } from 'react-dom'
import type { State, listErrors } from '../draft'

/** Editor card identifier for the input dimensions. */
export const INPUT_CARD = '__input__'

/** Reveal invalid fields for the current editing session and preserve focus after Calculate. */
export function useEditorNavigation(
  state: State, fieldErrors: ReturnType<typeof listErrors>, setPanelState: (shown: boolean) => void,
  setOpenId: (id: string) => void, setSelectedId: (id: string) => void,
) {
  const goToField = (fieldId: string, layerId: string = INPUT_CARD) => {
    // The field exists only once its card is unfolded.
    flushSync(() => { setPanelState(true); setOpenId(layerId) })
    const el = document.getElementById(fieldId)
    el?.focus()
    if (el instanceof HTMLInputElement) el.select()
    el?.closest('[data-layer-type]')?.scrollIntoView({ block: 'center' })
  }
  const goToLayer = (id: string) => {
    flushSync(() => {
      setPanelState(true)
      setSelectedId(id)
      setOpenId(id)
    })
    document.getElementById(`layer-row-${id}`)?.scrollIntoView({ block: 'center' })
  }
  // After an explicit Calculate, unfold the first problem and bring it into view. Focus and caret stay where
  // they are: a card being edited is not folded under the user.
  const lastAttempt = useRef(state.attempt)
  useEffect(() => {
    if (state.attempt === lastAttempt.current) return
    lastAttempt.current = state.attempt
    const first = fieldErrors[0]
    const failed = first ? (first.layerId ?? INPUT_CARD) : state.committed?.result.errors[0]?.id
    if (!failed) return
    setPanelState(true)
    const editing = document.activeElement?.closest('[data-testid="left-panel"] [data-card]')
    if (!editing) setOpenId(failed)
    const frame = requestAnimationFrame(() => {
      const target = (first && document.getElementById(first.fieldId)) ?? document.getElementById(`layer-row-${failed}`)
      target?.scrollIntoView({ block: 'center' })
    })
    return () => cancelAnimationFrame(frame)
  }, [state.attempt]) // eslint-disable-line react-hooks/exhaustive-deps

  return { goToField, goToLayer }
}
