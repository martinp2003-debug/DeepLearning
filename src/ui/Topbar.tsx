import { useLayoutEffect, useRef, useState, type Dispatch } from 'react'
import { ChevronDown, Moon, Sun } from 'lucide-react'
import type { Framework } from '@/engine'
import { PRESET_GROUPS, presets, type Preset } from '@/presets'
import { DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import type { Action } from './draft'
import type { Theme } from './theme'
import { Tex } from './Tex'
import { MOD, ShortcutsPopover } from './Shortcuts'

interface Props {
  framework: Framework
  theme: Theme
  dirty: boolean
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
  const [shown, setShown] = useState<{ preset: Preset; top: number } | null>(null)
  const preview = shown?.preset ?? null
  const list = useRef<HTMLDivElement>(null)
  const card = useRef<HTMLDivElement>(null)
  const setPreview = (preset: Preset | null, item?: HTMLElement) => {
    const menu = list.current
    setShown(preset && item && menu ? { preset, top: item.getBoundingClientRect().top - menu.getBoundingClientRect().top } : null)
  }
  // Align the card with the hovered row, clamped so it never leaves the menu's height.
  useLayoutEffect(() => {
    const el = card.current
    const menu = list.current
    if (!el || !menu || !shown) return
    el.style.marginTop = `${Math.max(0, Math.min(shown.top, menu.clientHeight - el.offsetHeight))}px`
  }, [shown])
  return (
    <header className="flex h-12 shrink-0 items-center gap-2 border-b-[1.5px] border-border bg-card px-3">
      <h1 className="mr-3 font-hand text-[24px] leading-none" title="Shapes · parameters · memory, with the math">NN Dims</h1>

      <DropdownMenu onOpenChange={() => setShown(null)}>
        <MenuButton testid="presets-menu">Presets</MenuButton>
        <DropdownMenuContent data-slot="presets-menu-content" className="flex w-max max-w-[calc(100vw-2rem)] items-start gap-2 overflow-visible bg-transparent p-0 shadow-none ring-0">
          <div ref={list} className="w-72 max-h-(--available-height) overflow-y-auto rounded-lg bg-popover p-1 shadow-md ring-1 ring-foreground/10" aria-label="Example architectures">
            {PRESET_GROUPS.map((group, i) => (
              <DropdownMenuGroup key={group}>
                {i > 0 && <DropdownMenuSeparator className="mx-0 my-0.5" />}
                <DropdownMenuLabel>{group}</DropdownMenuLabel>
                {presets.filter((pr) => pr.group === group).map((pr) => (
                  <DropdownMenuItem
                    key={pr.id}
                    data-testid={`preset-${pr.id}`}
                    aria-describedby={preview?.id === pr.id ? 'preset-description' : undefined}
                    onFocus={(e) => setPreview(pr, e.currentTarget)}
                    onMouseEnter={(e) => setPreview(pr, e.currentTarget)}
                    onClick={() => p.onPreset(pr.id)}
                    className="py-0.5 text-[13px]"
                  >
                    {pr.name}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuGroup>
            ))}
          </div>
          {preview && (
            <div ref={card} className="hidden w-72 shrink-0 rounded-lg bg-popover p-3 text-[12px] shadow-md ring-1 ring-foreground/10 sm:block" data-testid="preset-preview">
              <p id="preset-description">{preview.description}</p>
              {preview.objective && <div className="mt-2 overflow-x-auto pb-1"><Tex tex={preview.objective} /></div>}
            </div>
          )}
        </DropdownMenuContent>
      </DropdownMenu>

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
