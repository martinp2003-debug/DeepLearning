import { exportArchitecture } from '@/engine'
import { buildArchitecture, listErrors, type State } from './draft'

/** Prepare an export from the current draft and deliver it through the chosen browser API. */
export function editorExport(draft: State['draft'], flash: (message: string) => void) {
  const currentArchitecture = () => {
    const { arch, errors } = buildArchitecture(draft)
    if (!arch) {
      flash('Cannot export: ' + listErrors(draft, errors)[0].message)
      return null
    }
    return arch
  }
  const exportText = () => {
    const arch = currentArchitecture()
    if (!arch) return null
    try {
      return exportArchitecture(arch)
    } catch (e) {
      flash('Export failed: ' + (e instanceof Error ? e.message : String(e)))
      return null
    }
  }

  return {
    download() {
      const text = exportText()
      if (text === null) return
      const link = document.createElement('a')
      const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }))
      link.href = url
      link.download = `${(draft.name ?? 'architecture').replace(/[^\w-]+/g, '_')}.json`
      link.click()
      URL.revokeObjectURL(url)
    },
    async copy() {
      const text = exportText()
      if (text === null) return
      try {
        await navigator.clipboard.writeText(text)
        flash('JSON copied to clipboard')
      } catch {
        flash('Clipboard unavailable')
      }
    },
  }
}
