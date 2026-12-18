import { useState, type Dispatch } from 'react'
import { ChevronDown, Moon, Sun } from 'lucide-react'
import type { Framework } from '@/engine'
import { DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { ModelGallery } from './gallery/ModelGallery'
import { isFirstGalleryVisit, markGallerySeen } from './preferences'
import type { Action } from './draft'
import type { Theme } from './theme'
import { MOD, ShortcutsPopover } from './Shortcuts'

interface Props {
  framework: Framework
  theme: Theme
  dirty: boolean
  /** Name of the loaded architecture, shown as the page title. */
  modelName?: string
  /** The architecture differs from the model as it was loaded. */
  edited: boolean
  dispatch: Dispatch<Action>
  onPreset: (id: string) => void
  onExportDownload: () => void
  onExportCopy: () => void
  onImportJson: () => void
  onImportPyTorch: () => void
  onToggleTheme: () => void
}


function MenuButton({ testid, children }: { testid: string; children: React.ReactNode }) {
  return (
    <DropdownMenuTrigger data-testid={testid} className="btn">
      {children} <ChevronDown className="size-3 opacity-60" />
    </DropdownMenuTrigger>
  )
}

export function Topbar(p: Props) {
  // The gallery opens by itself on the very first visit, so a newcomer starts by choosing a model.
  const [galleryOpen, setGalleryOpen] = useState(isFirstGalleryVisit)
  const [welcome, setWelcome] = useState(isFirstGalleryVisit)
  return (
    <header className="flex h-12 shrink-0 items-center gap-2 border-b-[1.5px] border-border bg-card px-3">
      <h1 className="font-hand text-[17px] leading-none text-muted-foreground" title="Shapes · parameters · memory, with the math">NN Dims</h1>
      <span aria-hidden className="text-muted-foreground/50">/</span>

      <button
        type="button"
        data-testid="presets-menu"
        aria-haspopup="dialog"
        title="Choose another model"
        onClick={() => setGalleryOpen(true)}
        className="model-switch flex min-w-0 items-center gap-1.5 rounded-[6px_8px_7px_9px] px-2 py-0.5 hover:bg-accent"
      >
        <span data-testid="model-title" className="truncate font-hand text-[21px] leading-none">{p.modelName ?? 'Untitled network'}</span>
        {p.edited && <span className="shrink-0 text-[11px] text-muted-foreground">· edited</span>}
        <ChevronDown className="size-4 shrink-0 opacity-60" />
      </button>
      <ModelGallery
        open={galleryOpen}
        welcome={welcome}
        currentName={p.modelName}
        onOpenChange={(o) => {
          setGalleryOpen(o)
          if (!o) { markGallerySeen(); setWelcome(false) }
        }}
        onPick={(id) => {
          p.onPreset(id)
          setGalleryOpen(false)
          markGallerySeen()
          setWelcome(false)
        }}
      />

      <DropdownMenu>
        <MenuButton testid="file-menu">File</MenuButton>
        <DropdownMenuContent className="w-56">
          <DropdownMenuGroup>
            <DropdownMenuLabel>Import</DropdownMenuLabel>
            <DropdownMenuItem data-testid="import-json-item" onClick={p.onImportJson}>JSON (file or paste)…</DropdownMenuItem>
            <DropdownMenuItem data-testid="import-pytorch-item" onClick={p.onImportPyTorch}>PyTorch code…</DropdownMenuItem>
          </DropdownMenuGroup>
          <DropdownMenuSeparator />
          <DropdownMenuGroup>
            <DropdownMenuLabel>Export</DropdownMenuLabel>
            <DropdownMenuItem data-testid="export-download" onClick={p.onExportDownload}>Download .json</DropdownMenuItem>
            <DropdownMenuItem data-testid="export-copy" onClick={p.onExportCopy}>Copy JSON</DropdownMenuItem>
          </DropdownMenuGroup>
        </DropdownMenuContent>
      </DropdownMenu>

      <div className="flex-1" />

      <div role="radiogroup" aria-label="Framework" className="flex overflow-hidden rounded-[6px_8px_7px_9px] border-[1.5px] border-border">
        {(['pytorch', 'keras'] as const).map((f) => (
          <button
            key={f}
            type="button"
            role="radio"
            aria-checked={p.framework === f}
            data-testid={`framework-${f}`}
            onClick={() => p.dispatch({ type: 'setFramework', framework: f })}
            className={`h-7 px-2.5 text-[12px] ${p.framework === f ? 'bg-primary text-primary-foreground' : 'hover:bg-accent'}`}
          >
            {f === 'pytorch' ? 'PyTorch' : 'Keras'}
          </button>
        ))}
      </div>

      <ShortcutsPopover />

      <button type="button" data-testid="theme-toggle" aria-label={p.theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} title="Light / dark" className="btn-ghost size-8" onClick={p.onToggleTheme}>
        {p.theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
      </button>

      <button
        type="button"
        data-testid="calc-button"
        data-dirty={p.dirty || undefined}
        title={p.dirty ? 'Compute shapes, parameters and memory from your changes' : 'Results are up to date'}
        onClick={() => p.dispatch({ type: 'calculate' })}
        className="btn-primary calc-button ml-1 h-8 gap-2 px-3.5 text-[13px] font-medium"
      >
        Calculate
        <kbd className="rounded border border-primary-foreground/40 px-1 font-mono text-[10px] opacity-85">{MOD}+↵</kbd>
      </button>
    </header>
  )
}
