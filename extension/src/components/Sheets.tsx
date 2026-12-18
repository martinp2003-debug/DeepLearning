import { Fragment, useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { Bookmark, Check, Copy, Search, Trash2, X } from 'lucide-react'
import {
  DTYPE_LABEL,
  getLayerDef,
  importArchitecture,
  listLayerDefs,
  parsePyTorch,
  type PyTorchImport,
} from '@/engine'
import { PRESET_GROUPS, presets } from '@/presets'
import { extCategoryKey as categoryKey, extCategoryOf as categoryOf, orderByCategory } from '../categories'
import { fitsRank, searchLayers } from '@/ui/layerSearch'
import { draftFromArchitecture, draftFromLayers, inputLabels, type Draft, type SavedModel } from '../state'

/* ---------- Shared overlay sheet for narrow side panel ---------- */

function Sheet({
  title,
  testid,
  onClose,
  children,
}: {
  title: string
  testid: string
  onClose: () => void
  children: ReactNode
}) {
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/35 p-2.5 pt-10 dark:bg-black/60"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        data-testid={testid}
        className="sketch-pop flex max-h-[calc(100vh-3.5rem)] w-full max-w-md flex-col overflow-hidden bg-popover text-popover-foreground"
      >
        <div className="flex items-center justify-between border-b-[1.5px] border-border bg-card px-3 py-2">
          <h2 className="font-hand text-[17px] leading-none">{title}</h2>
          <button type="button" aria-label="Close" onClick={onClose} className="btn-ghost size-6">
            <X className="size-3.5" />
          </button>
        </div>
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto p-3">{children}</div>
      </div>
    </div>
  )
}

/* ---------- Grouped Presets ---------- */

export function PresetsSheet({
  onSelect,
  onClose,
}: {
  onSelect: (presetId: string) => void
  onClose: () => void
}) {
  return (
    <Sheet title="Presets" testid="presets-sheet" onClose={onClose}>
      <div className="space-y-3">
        {PRESET_GROUPS.map((group) => {
          const items = presets.filter((p) => p.group === group)
          if (items.length === 0) return null
          return (
            <div key={group}>
              <div className="mb-1 font-hand text-[13px] text-muted-foreground">{group}</div>
              <div className="space-y-1">
                {items.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    data-testid={`preset-${p.id}`}
                    onClick={() => {
                      onSelect(p.id)
                      onClose()
                    }}
                    className="group flex w-full cursor-pointer flex-col rounded-[6px_8px_7px_9px] border border-transparent px-2 py-1.5 text-left hover:border-border hover:bg-accent"
                  >
                    <span className="text-[12.5px] font-medium">{p.name}</span>
                    <span className="line-clamp-2 text-[11px] leading-snug text-muted-foreground group-hover:line-clamp-none group-focus-visible:line-clamp-none">{p.description}</span>
                  </button>
                ))}
              </div>
            </div>
          )
        })}
      </div>
    </Sheet>
  )
}

/* ---------- Saved Models ---------- */

export function SavedModelsSheet({
  savedModels,
  activeModelId,
  defaultName,
  onSave,
  onSwitch,
  onDelete,
  onClose,
}: {
  savedModels: SavedModel[]
  activeModelId: string | null
  defaultName: string
  onSave: (name: string, asNew: boolean) => void
  onSwitch: (id: string) => void
  onDelete: (id: string) => void
  onClose: () => void
}) {
  const [name, setName] = useState(defaultName)
  const hasActive = Boolean(activeModelId && savedModels.some((m) => m.id === activeModelId))

  const submit = (asNew: boolean) => {
    if (!name.trim()) return
    onSave(name.trim(), asNew)
  }

  return (
    <Sheet title="Saved models" testid="models-sheet" onClose={onClose}>
      <div className="space-y-2 border-b border-dashed border-border pb-3">
        <label htmlFor="save-model-name" className="block text-[11px] text-muted-foreground">
          Save current layers &amp; precision
        </label>
        <div className="flex gap-1.5">
          <input
            id="save-model-name"
            data-testid="save-model-name"
            className="field min-w-0 flex-1 font-sans"
            placeholder="Model name…"
            value={name}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault()
                submit(false)
              }
            }}
          />
          <button
            type="button"
            data-testid="save-model-submit"
            disabled={!name.trim()}
            onClick={() => submit(false)}
            className="btn-primary h-[1.625rem] px-2.5"
          >
            {hasActive ? 'Update' : 'Save'}
          </button>
        </div>
        {hasActive && (
          <button
            type="button"
            data-testid="save-model-as-new"
            disabled={!name.trim()}
            onClick={() => submit(true)}
            className="cursor-pointer text-[11px] text-muted-foreground underline decoration-dotted underline-offset-2 hover:text-foreground disabled:opacity-40"
          >
            Save as a new model instead
          </button>
        )}
      </div>

      <div className="mt-3 space-y-1.5">
        {savedModels.length === 0 ? (
          <p className="py-4 text-center text-[11.5px] text-muted-foreground" data-testid="models-empty">
            No saved models yet. Give your current architecture a name above to keep it here.
          </p>
        ) : (
          savedModels.map((m) => {
            const active = m.id === activeModelId
            return (
              <div
                key={m.id}
                data-testid={`saved-model-${m.id}`}
                className={`flex items-center gap-1.5 rounded-[6px_8px_7px_9px] border-[1.5px] px-2 py-1.5 ${
                  active ? 'border-primary bg-accent/60' : 'border-border bg-card'
                }`}
              >
                <button
                  type="button"
                  data-testid={`switch-model-${m.id}`}
                  onClick={() => {
                    onSwitch(m.id)
                    onClose()
                  }}
                  className="min-w-0 flex-1 cursor-pointer text-left"
                >
                  <div className="flex items-center gap-1.5">
                    {active ? (
                      <Check className="size-3 shrink-0 text-primary" />
                    ) : (
                      <Bookmark className="size-3 shrink-0 text-muted-foreground" />
                    )}
                    <span className="truncate font-medium">{m.name}</span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10.5px] text-muted-foreground">
                    ({m.draft.input.join(', ')}) · {m.draft.layers.length} layers · {DTYPE_LABEL[m.dtype]}
                  </div>
                </button>
                <button
                  type="button"
                  aria-label={`Delete ${m.name}`}
                  title={`Delete ${m.name}`}
                  data-testid={`delete-model-${m.id}`}
                  onClick={() => onDelete(m.id)}
                  className="btn-ghost size-6 shrink-0 hover:text-destructive"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </div>
            )
          })
        )}
      </div>
    </Sheet>
  )
}

/* ---------- Add Layer Picker ---------- */

export function AddLayerSheet({
  rank,
  onAdd,
  onClose,
}: {
  rank: number
  onAdd: (layerType: string) => void
  onClose: () => void
}) {
  const [q, setQ] = useState('')
  const [active, setActive] = useState(0)
  const listRef = useRef<HTMLDivElement>(null)
  const matches = useMemo(() => {
    const found = searchLayers(listLayerDefs(), q, rank)
    return q.trim() ? found : orderByCategory(found)
  }, [q, rank])
  const current = matches[Math.min(active, Math.max(0, matches.length - 1))]

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.metaKey || e.ctrlKey) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      const next = (active + (e.key === 'ArrowDown' ? 1 : -1) + matches.length) % (matches.length || 1)
      setActive(next)
      // After the render: the active row grows to show its full description.
      requestAnimationFrame(() => listRef.current?.querySelectorAll('[role="option"]')[next]?.scrollIntoView({ block: 'nearest' }))
    } else if (e.key === 'Enter' && current) {
      e.preventDefault()
      onAdd(current.type)
      onClose()
    }
  }

  return (
    <Sheet title="Add a layer" testid="add-layer-sheet" onClose={onClose}>
      <div className="relative mb-2">
        <Search className="pointer-events-none absolute left-2 top-1.5 size-3.5 text-muted-foreground" />
        <input
          autoFocus
          role="combobox"
          aria-expanded
          aria-controls="ext-add-layer-list"
          aria-label="Search a layer"
          data-testid="add-layer-search"
          className="field w-full pl-7"
          placeholder="Search (Conv, LSTM, Dense…)"
          autoComplete="off"
          spellCheck={false}
          value={q}
          onChange={(e) => {
            setQ(e.target.value)
            setActive(0)
          }}
          onKeyDown={onKeyDown}
        />
      </div>

      <div ref={listRef} id="ext-add-layer-list" role="listbox" className="min-h-0 flex-1 overflow-y-auto">
        {matches.length === 0 && (
          <p className="p-2 text-[11.5px] text-muted-foreground">
            No layer matches “{q.trim()}”. Try Conv, Pool, Linear, LSTM or Attention.
          </p>
        )}
        {matches.map((d, i) => {
          const cat = categoryOf(d.type)
          const heading = !q.trim() && (i === 0 || categoryKey(matches[i - 1].type) !== categoryKey(d.type))
          return (
            <Fragment key={d.type}>
              {heading && (
                <div className="sticky top-0 bg-popover pt-1.5 pb-0.5 font-hand text-[13px] text-muted-foreground">
                  {cat.label}
                </div>
              )}
              <button
                type="button"
                role="option"
                aria-selected={d === current}
                data-testid={`add-${d.type}`}
                onClick={() => {
                  onAdd(d.type)
                  onClose()
                }}
                onMouseMove={() => setActive(i)}
                className={`flex w-full cursor-pointer items-baseline gap-2 rounded px-1.5 py-1 text-left ${
                  d === current ? 'bg-accent' : ''
                }`}
              >
                <span
                  className="size-2.5 shrink-0 rounded-sm border border-black/30"
                  style={{ background: cat.color }}
                />
                <span className="shrink-0 font-mono text-[11.5px] font-medium">{d.type}</span>
                <span className={`min-w-0 text-[10.5px] leading-snug text-muted-foreground ${d === current ? '' : 'line-clamp-2'}`}>{d.description}</span>
              </button>
            </Fragment>
          )
        })}
      </div>
    </Sheet>
  )
}

/* ---------- Import PyTorch (static parser, never eval) ---------- */

function splitShape(shape: string): string[] {
  const text = shape.trim()
  const wrapped = (text.startsWith('(') && text.endsWith(')')) || (text.startsWith('[') && text.endsWith(']'))
  const body = wrapped ? text.slice(1, -1).trim() : text
  if (!/^\d+(?:(?:\s*[,x×*]\s*|\s+)\d+)*$/.test(body)) return []
  const dimensions = body.split(/\s*[,x×*]\s*|\s+/)
  return dimensions.every((d) => Number.isSafeInteger(Number(d)) && Number(d) > 0) ? dimensions : []
}

export function ImportPyTorchSheet({
  currentInput,
  onApply,
  onClose,
}: {
  currentInput: string[]
  onApply: (layers: Draft['layers'], input: string[], report: PyTorchImport) => void
  onClose: () => void
}) {
  const [code, setCode] = useState('')
  const [parsed, setParsed] = useState<PyTorchImport | null>(null)
  const [shape, setShape] = useState('')

  const analyze = () => {
    const p = parsePyTorch(code)
    setParsed(p)
    setShape((p.inputHint?.map(String) ?? currentInput).join(', '))
  }

  const unknownTypes = parsed?.layers.filter((l) => !getLayerDef(l.type)).map((l) => l.type) ?? []
  const notes = parsed?.warnings.filter((warning) => !parsed.parameterWarnings.includes(warning)) ?? []
  const known = parsed?.layers.filter((l) => getLayerDef(l.type)) ?? []
  const dims = splitShape(shape)
  const first = known[0]?.type
  const misfit = first !== undefined && dims.length > 0 && !fitsRank(first, dims.length)
  const ready = known.length > 0 && dims.length > 0

  return (
    <Sheet title="Paste PyTorch code" testid="import-pytorch-sheet" onClose={onClose}>
      <p className="mb-2 text-[11.5px] text-muted-foreground">
        Static parser (never executes code). Paste <code className="font-mono">nn.Sequential</code> or a module with{' '}
        <code className="font-mono">__init__</code> / <code className="font-mono">forward()</code>.
      </p>

      <textarea
        data-testid="import-pytorch-text"
        className="field h-36 w-full resize-y p-2 font-mono text-[11.5px]"
        placeholder={'# input: (16, 3, 128, 128)\nnn.Sequential(\n  nn.Conv2d(3, 64, 3, padding=1),\n  nn.ReLU(),\n)'}
        value={code}
        onChange={(e) => {
          setCode(e.target.value)
          setParsed(null)
        }}
        spellCheck={false}
      />

      {parsed && (
        <div
          data-testid="import-pytorch-report"
          className="mt-2 space-y-1.5 rounded-[6px_8px_7px_9px] border-[1.5px] border-dashed border-border p-2 text-[11.5px]"
        >
          <p>
            <strong>{known.length}</strong> {known.length === 1 ? 'layer' : 'layers'} recognized
            {parsed.inputHint && (
              <>
                {' '}
                · input <span className="font-mono">({parsed.inputHint.join(', ')})</span>
              </>
            )}
          </p>
          {unknownTypes.length > 0 && (
            <p className="text-destructive">Unsupported layer types: {unknownTypes.join(', ')}</p>
          )}
          {parsed.unverifiedForward && (
            <p className="font-medium text-destructive">Partial preview: layer order comes from __init__. Forward execution is unverified.</p>
          )}
          {parsed.parameterWarnings.length > 0 && (
            <ul className="list-disc space-y-0.5 pl-5 text-destructive">
              {parsed.parameterWarnings.map((warning) => <li key={warning}>{warning}</li>)}
            </ul>
          )}
          {parsed.unsupported.length > 0 && (
            <div>
              <p className="font-medium text-destructive">
                Skipped: {parsed.unsupported.length} unsupported {parsed.unsupported.length === 1 ? 'line' : 'lines'}
              </p>
              <ul className="mt-1 space-y-0.5 text-[11px]">
                {parsed.unsupported.map((u, i) => (
                  <li key={i} className="break-all font-mono">
                    L{u.line}: {u.text} — <span className="font-sans text-destructive">{u.reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {notes.length > 0 && (
            <details className="text-[11px] text-muted-foreground">
              <summary className="cursor-pointer">{notes.length} notes</summary>
              <ul className="mt-1 list-disc pl-4">
                {notes.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}

      {parsed && known.length > 0 && (
        <div className="mt-2">
          <label htmlFor="ext-pytorch-input" className="mb-0.5 block text-[11px]">
            Input shape{' '}
            {dims.length > 0 && (
              <span className="font-mono text-muted-foreground">({inputLabels(dims.length, first).join(', ')})</span>
            )}
          </label>
          <input
            id="ext-pytorch-input"
            data-testid="import-pytorch-input"
            className="field w-full"
            value={shape}
            autoComplete="off"
            aria-invalid={misfit || dims.length === 0 || undefined}
            onChange={(e) => setShape(e.target.value)}
          />
          {dims.length === 0 && (
            <p className="mt-0.5 text-[11px] text-destructive">Enter positive integers, e.g. 16, 3, 128, 128.</p>
          )}
          {misfit && (
            <p className="mt-0.5 text-[11px] text-destructive">
              {first} does not accept a rank-{dims.length} tensor.
            </p>
          )}
        </div>
      )}

      <div className="mt-3 flex items-center justify-end gap-2">
        <button
          type="button"
          className="btn"
          data-testid="import-pytorch-analyze"
          disabled={!code.trim()}
          onClick={analyze}
        >
          Read code
        </button>
        <button
          type="button"
          className="btn-primary"
          data-testid="import-pytorch-apply"
          disabled={!ready}
          onClick={() => {
            if (!parsed || !ready) return
            onApply(draftFromLayers(known), dims, parsed)
            onClose()
          }}
        >
          Import &amp; calculate
        </button>
      </div>
    </Sheet>
  )
}

/* ---------- Import / Export JSON ---------- */

export function ImportJsonSheet({
  onApply,
  onCopyCurrent,
  onClose,
}: {
  onApply: (draft: Draft) => void
  onCopyCurrent: () => void
  onClose: () => void
}) {
  const [text, setText] = useState('')
  const [errors, setErrors] = useState<string[]>([])

  const apply = () => {
    const r = importArchitecture(text)
    if (!r.ok) {
      setErrors(r.errors)
      return
    }
    setErrors([])
    onApply(draftFromArchitecture(r.architecture))
    onClose()
  }

  return (
    <Sheet title="JSON import / export" testid="import-json-sheet" onClose={onClose}>
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="text-[11.5px] text-muted-foreground">Paste NN Dims JSON below, or copy current.</span>
        <button type="button" className="btn h-6.5 px-2 text-[11px]" onClick={onCopyCurrent}>
          <Copy className="size-3" />
          Copy current
        </button>
      </div>

      <textarea
        data-testid="import-json-text"
        className="field h-40 w-full resize-y p-2 font-mono text-[11.5px]"
        placeholder='{"version": 1, "framework": "pytorch", "input": [16, 3, 128, 128], "layers": [...]}'
        value={text}
        onChange={(e) => {
          setText(e.target.value)
          setErrors([])
        }}
        spellCheck={false}
      />

      {errors.length > 0 && (
        <ul className="mt-2 list-disc pl-4 text-[11px] text-destructive" role="alert" data-testid="import-json-errors">
          {errors.map((e, i) => (
            <li key={i}>{e}</li>
          ))}
        </ul>
      )}

      <div className="mt-3 flex justify-end">
        <button
          type="button"
          className="btn-primary"
          data-testid="import-json-apply"
          disabled={!text.trim()}
          onClick={apply}
        >
          Replace &amp; calculate
        </button>
      </div>
    </Sheet>
  )
}
