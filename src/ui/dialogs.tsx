import { useRef, useState } from 'react'
import { getLayerDef, importArchitecture, parsePyTorch, type PyTorchImport } from '@/engine'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { draftFromArchitecture, draftFromLayers, type Draft } from './draft'

interface BaseProps {
  open: boolean
  onOpenChange: (o: boolean) => void
}

export function ImportJsonDialog({ open, onOpenChange, onApply }: BaseProps & { onApply: (d: Draft) => void }) {
  const [text, setText] = useState('')
  const [errors, setErrors] = useState<string[]>([])
  const [warnings, setWarnings] = useState<string[]>([])
  const fileRef = useRef<HTMLInputElement>(null)

  const run = (src: string) => {
    const r = importArchitecture(src)
    if (!r.ok) {
      setErrors(r.errors)
      setWarnings([])
      return
    }
    setErrors([])
    setWarnings(r.warnings)
    onApply(draftFromArchitecture(r.architecture))
    setText('')
    onOpenChange(false)
  }
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-xl gap-2 p-4" data-testid="import-json-dialog">
        <DialogHeader>
          <DialogTitle className="font-hand text-lg font-normal">Import JSON</DialogTitle>
          <DialogDescription>Choose a file or paste an exported architecture. It replaces the current one.</DialogDescription>
        </DialogHeader>
        <input
          ref={fileRef}
          type="file"
          accept="application/json,.json"
          className="hidden"
          data-testid="import-json-file"
          onChange={async (e) => {
            const f = e.target.files?.[0]
            e.target.value = ''
            if (f) run(await f.text())
          }}
        />
        <button type="button" className="btn w-fit" onClick={() => fileRef.current?.click()}>
          Choose a .json file…
        </button>
        <textarea data-testid="import-json-text" className="field h-48 w-full resize-y p-2 font-mono text-[12px]" placeholder='{"version": 1, "framework": "pytorch", …}' value={text} onChange={(e) => setText(e.target.value)} spellCheck={false} />
        {errors.length > 0 && (
          <ul className="text-destructive" data-testid="import-json-errors">
            {errors.map((e, i) => (
              <li key={i}>{e}</li>
            ))}
          </ul>
        )}
        {warnings.length > 0 && <ul className="text-amber-700 dark:text-amber-300">{warnings.map((w, i) => <li key={i}>⚠ {w}</li>)}</ul>}
        <DialogFooter>
          <button type="button" className="btn-primary" data-testid="import-json-apply" disabled={!text.trim()} onClick={() => run(text)}>
            Import
          </button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

export function ImportPyTorchDialog({ open, onOpenChange, onApply }: BaseProps & { onApply: (layers: Draft['layers'], input: number[] | null) => void }) {
  const [code, setCode] = useState('')
  const [parsed, setParsed] = useState<PyTorchImport | null>(null)
  const analyze = () => setParsed(parsePyTorch(code))
  const unknownTypes = parsed?.layers.filter((l) => !getLayerDef(l.type)).map((l) => l.type) ?? []
  const apply = () => {
    if (!parsed) return
    onApply(draftFromLayers(parsed.layers.filter((l) => getLayerDef(l.type))), parsed.inputHint)
    setParsed(null)
    setCode('')
    onOpenChange(false)
  }
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-2xl gap-2 p-4" data-testid="import-pytorch-dialog">
        <DialogHeader>
          <DialogTitle className="font-hand text-lg font-normal">Import PyTorch code</DialogTitle>
          <DialogDescription>Static analysis of nn.Sequential(...) or an __init__; code is never executed. Review the report before applying.</DialogDescription>
        </DialogHeader>
        <textarea
          data-testid="import-pytorch-text"
          className="field h-48 w-full resize-y p-2 font-mono text-[12px]"
          placeholder={'# input: (16, 3, 128, 128)\nnn.Sequential(\n  nn.Conv2d(3, 64, 7, padding=3),\n  …'}
          value={code}
          onChange={(e) => {
            setCode(e.target.value)
            setParsed(null)
          }}
          spellCheck={false}
        />
        {parsed && (
          <div className="max-h-48 space-y-1 overflow-y-auto" data-testid="import-pytorch-report">
            <p>
              <strong>{parsed.layers.length}</strong> layer(s) recognized
              {parsed.inputHint && <> · input hint <span className="font-mono">({parsed.inputHint.join(', ')})</span></>}
            </p>
            {unknownTypes.length > 0 && <p className="text-destructive">Not available in this app (will be skipped): {unknownTypes.join(', ')}</p>}
            {parsed.unsupported.length > 0 && (
              <div>
                <p className="font-medium text-destructive">Unsupported ({parsed.unsupported.length})</p>
                <ul data-testid="import-pytorch-unsupported">
                  {parsed.unsupported.map((u, i) => (
                    <li key={i} className="font-mono text-[12px]">
                      <span className="text-muted-foreground">line {u.line}</span> {u.text} <span className="font-sans text-destructive">— {u.reason}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {parsed.warnings.map((w, i) => (
              <p key={i} className="text-amber-700 dark:text-amber-300">⚠ {w}</p>
            ))}
          </div>
        )}
        <DialogFooter>
          <button type="button" className="btn" data-testid="import-pytorch-analyze" disabled={!code.trim()} onClick={analyze}>
            Analyze
          </button>
          <button type="button" className="btn-primary" data-testid="import-pytorch-apply" disabled={!parsed || parsed.layers.length === 0} onClick={apply}>
            Apply
          </button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
