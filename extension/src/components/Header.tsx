import { useEffect, useRef, useState } from 'react'
import { Bookmark, ChevronDown, Code2, Copy, FileJson, Moon, Sun } from 'lucide-react'
import type { ResolvedTheme } from '../theme'

interface Props {
  activeModelName?: string
  savedCount: number
  theme: ResolvedTheme
  onOpenModels: () => void
  onOpenPresets: () => void
  onImportPyTorch: () => void
  onImportJson: () => void
  onCopyJson: () => void
  onToggleTheme: () => void
}

export function Header({
  activeModelName,
  savedCount,
  theme,
  onOpenModels,
  onOpenPresets,
  onImportPyTorch,
  onImportJson,
  onCopyJson,
  onToggleTheme,
}: Props) {
  const [ioOpen, setIoOpen] = useState(false)
  const ioRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!ioOpen) return
    const onPointerDown = (e: PointerEvent) => {
      if (!ioRef.current?.contains(e.target as Node)) setIoOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIoOpen(false)
    }
    window.addEventListener('pointerdown', onPointerDown)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('pointerdown', onPointerDown)
      window.removeEventListener('keydown', onKey)
    }
  }, [ioOpen])

  return (
    <header className="sticky top-0 z-30 flex h-10 shrink-0 items-center gap-1.5 border-b-[1.5px] border-border bg-card px-2.5">
      <div className="flex min-w-0 items-baseline gap-1.5">
        <h1 className="shrink-0 font-hand text-[19px] leading-none">NN Dims</h1>
        {activeModelName && (
          <span
            className="truncate text-[11px] text-muted-foreground"
            title={activeModelName}
            data-testid="active-model-name"
          >
            · {activeModelName}
          </span>
        )}
      </div>

      <div className="flex-1" />

      <button
        type="button"
        data-testid="models-button"
        onClick={onOpenModels}
        className="btn h-7 px-2"
        title="Saved models"
      >
        <Bookmark className="size-3" />
        <span>Models</span>
        {savedCount > 0 && (
          <span className="rounded bg-secondary px-1 font-mono text-[10px] tabular-nums text-muted-foreground">
            {savedCount}
          </span>
        )}
      </button>

      <button
        type="button"
        data-testid="presets-button"
        onClick={onOpenPresets}
        className="btn h-7 px-2"
        title="Load a preset architecture"
      >
        <span>Presets</span>
        <ChevronDown className="size-3 opacity-60" />
      </button>

      <div ref={ioRef} className="relative">
        <button
          type="button"
          data-testid="io-button"
          aria-expanded={ioOpen}
          aria-haspopup="menu"
          onClick={() => setIoOpen((v) => !v)}
          className="btn h-7 px-2"
          title="Import PyTorch or JSON, copy JSON"
        >
          <span>I/O</span>
          <ChevronDown className="size-3 opacity-60" />
        </button>
        {ioOpen && (
          <div
            role="menu"
            data-testid="io-menu"
            className="sketch-pop absolute right-0 top-8 z-40 w-44 bg-popover p-1 text-[12px] text-popover-foreground"
          >
            <button
              type="button"
              role="menuitem"
              data-testid="io-pytorch"
              className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left hover:bg-accent"
              onClick={() => {
                setIoOpen(false)
                onImportPyTorch()
              }}
            >
              <Code2 className="size-3.5 text-muted-foreground" />
              Paste PyTorch code…
            </button>
            <button
              type="button"
              role="menuitem"
              data-testid="io-import-json"
              className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left hover:bg-accent"
              onClick={() => {
                setIoOpen(false)
                onImportJson()
              }}
            >
              <FileJson className="size-3.5 text-muted-foreground" />
              Import JSON…
            </button>
            <div className="my-1 border-t border-border" />
            <button
              type="button"
              role="menuitem"
              data-testid="io-copy-json"
              className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left hover:bg-accent"
              onClick={() => {
                setIoOpen(false)
                onCopyJson()
              }}
            >
              <Copy className="size-3.5 text-muted-foreground" />
              Copy JSON
            </button>
          </div>
        )}
      </div>

      <button
        type="button"
        data-testid="theme-toggle"
        aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        title="Toggle light / dark"
        className="btn-ghost size-7 shrink-0"
        onClick={onToggleTheme}
      >
        {theme === 'dark' ? <Sun className="size-3.5" /> : <Moon className="size-3.5" />}
      </button>
    </header>
  )
}
