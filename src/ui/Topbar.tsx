import { type Dispatch } from 'react'
import { ChevronDown, Moon, Sun } from 'lucide-react'
import type { Framework } from '@/engine'
import { PRESET_GROUPS, presets } from '@/presets'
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
  return (
    <header className="flex h-12 shrink-0 items-center gap-2 border-b-[1.5px] border-border bg-card px-3">
      <h1 className="mr-3 font-hand text-[24px] leading-none" title="Shapes · parameters · memory, with the math">NN Dims</h1>

      <DropdownMenu>
        <MenuButton testid="presets-menu">Presets</MenuButton>
        <DropdownMenuContent className="w-96">
          <p className="px-1.5 py-1 font-hand text-[14px] text-muted-foreground">Example architectures — replaces the current one</p>
          {PRESET_GROUPS.map((group) => (
            <DropdownMenuGroup key={group}>
              <DropdownMenuSeparator />
              <DropdownMenuLabel className="font-hand text-[15px] font-normal text-foreground">{group}</DropdownMenuLabel>
              {presets.filter((pr) => pr.group === group).map((pr) => (
                <DropdownMenuItem key={pr.id} data-testid={`preset-${pr.id}`} onClick={() => p.onPreset(pr.id)} className="flex-col items-start gap-0">
                  <span className="font-medium">{pr.name}</span>
                  <span className="text-[11px] text-muted-foreground">{pr.description}</span>
                  {pr.objective && (
                    <span className="max-w-full overflow-x-auto py-0.5 text-[11px]">
                      <Tex tex={pr.objective} />
                    </span>
                  )}
                </DropdownMenuItem>
              ))}
            </DropdownMenuGroup>
          ))}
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
