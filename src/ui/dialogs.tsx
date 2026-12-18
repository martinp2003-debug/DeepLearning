import { useRef, useState } from 'react'
import { getLayerDef, importArchitecture, parsePyTorch, type PyTorchImport } from '@/engine'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { draftFromArchitecture, draftFromLayers, inputLabels, type Draft } from './draft'
import { fitsRank } from './layerSearch'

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
      <DialogContent className="gap-2 p-4 sm:max-w-xl" data-testid="import-json-dialog">
        <DialogHeader>
          <DialogTitle className="font-hand text-lg font-normal">Import JSON</DialogTitle>
          <DialogDescription>Open an NN Dims file or paste its JSON.</DialogDescription>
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
          <ul className="list-disc pl-5 text-destructive" data-testid="import-json-errors" role="alert">
            {errors.map((e, i) => (
              <li key={i}>{e}</li>
            ))}
          </ul>
        )}
        {warnings.length > 0 && (
          <ul className="list-disc pl-5 text-amber-800 dark:text-amber-200">
            {warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        )}
        <DialogFooter>
          <button type="button" className="btn-primary" data-testid="import-json-apply" disabled={!text.trim()} onClick={() => run(text)}>
            Replace network and calculate
          </button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

interface PyTorchProps extends BaseProps {
  /** Input tensor of the current network: the starting value when the code does not give one. */
  currentInput: string[]
  onApply: (layers: Draft['layers'], input: string[], report: PyTorchImport) => void
}

function splitShape(shape: string): string[] {
  const text = shape.trim()
  const wrapped = (text.startsWith('(') && text.endsWith(')')) || (text.startsWith('[') && text.endsWith(']'))
  const body = wrapped ? text.slice(1, -1).trim() : text
  if (!/^\d+(?:(?:\s*[,x×*]\s*|\s+)\d+)*$/.test(body)) return []
  const dimensions = body.split(/\s*[,x×*]\s*|\s+/)
  return dimensions.every((d) => Number.isSafeInteger(Number(d)) && Number(d) > 0) ? dimensions : []
}

export function ImportPyTorchDialog({ open, onOpenChange, currentInput, onApply }: PyTorchProps) {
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
  const apply = () => {
    if (!parsed || !ready) return
    onApply(draftFromLayers(known), dims, parsed)
    setParsed(null)
    setCode('')
    onOpenChange(false)
  }
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="gap-2 p-4 sm:max-w-2xl" data-testid="import-pytorch-dialog">
        <DialogHeader>
          <DialogTitle className="font-hand text-lg font-normal">Import PyTorch code</DialogTitle>
          <DialogDescription>
            Paste <code className="font-mono">nn.Sequential</code> or a module with <code className="font-mono">__init__</code> and a simple <code className="font-mono">forward()</code>.
          </DialogDescription>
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
          <div className="max-h-56 space-y-2 overflow-y-auto rounded-[6px_8px_7px_9px] border-[1.5px] border-dashed border-border p-2" data-testid="import-pytorch-report">
            <p>
              <strong>{parsed.layers.length - unknownTypes.length}</strong> {parsed.layers.length - unknownTypes.length === 1 ? 'layer' : 'layers'} recognized
              {parsed.inputHint ? (
                <>
                  {' '}· input <span className="font-mono">({parsed.inputHint.join(', ')})</span> from the <span className="font-mono whitespace-nowrap"># input:</span> comment
                </>
              ) : (
                <span className="text-muted-foreground"> · the code does not give the input shape: check it below</span>
              )}
            </p>
            {unknownTypes.length > 0 && <p className="text-destructive">Not available in this app (will be skipped): {unknownTypes.join(', ')}</p>}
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
                <p className="font-medium text-destructive">Skipped: {parsed.unsupported.length} unsupported {parsed.unsupported.length === 1 ? 'line' : 'lines'}</p>
                <ul data-testid="import-pytorch-unsupported" className="mt-1 space-y-1">
                  {parsed.unsupported.map((u, i) => (
                    <li key={i} className="grid grid-cols-[3.5rem_minmax(0,1fr)] gap-x-2">
                      <span className="font-mono text-[12px] text-muted-foreground">line {u.line}</span>
                      <span>
                        <code className="font-mono text-[12px] break-all">{u.text}</code>
                        <span className="block text-[12px] text-destructive">{u.reason}</span>
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {notes.length > 0 && (
              <details className="text-[12px] text-muted-foreground">
                <summary className="cursor-pointer select-none">
                  {notes.length} {notes.length === 1 ? 'note' : 'notes'}
                </summary>
                <ul className="mt-1 list-disc space-y-0.5 pl-5">
                  {notes.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        )}
        {parsed && known.length > 0 && (
          <div>
            <label htmlFor="import-pytorch-input" className="mb-0.5 block text-[12px]">
              Input shape, batch size first{' '}
              {dims.length > 0 && <span className="font-mono text-muted-foreground">({inputLabels(dims.length, first).join(', ')})</span>}
            </label>
            <input
              id="import-pytorch-input"
              data-testid="import-pytorch-input"
              className="field w-64"
              value={shape}
              autoComplete="off"
              aria-invalid={misfit || dims.length === 0 || undefined}
              aria-describedby="import-pytorch-input-note"
              onChange={(e) => setShape(e.target.value)}
            />
            <p id="import-pytorch-input-note" className="mt-0.5 text-[12px] text-destructive" data-testid="import-pytorch-input-note">
              {dims.length === 0 && 'Enter positive whole dimensions, for example 16, 3, 128, 128.'}
              {misfit && `${first} cannot read a tensor with ${dims.length} ${dims.length === 1 ? 'dimension' : 'dimensions'}: enter the shape used in your exercise.`}
            </p>
          </div>
        )}
        <DialogFooter>
          <button type="button" className="btn" data-testid="import-pytorch-analyze" disabled={!code.trim()} onClick={analyze}>
            Read the code
          </button>
          <button type="button" className="btn-primary" data-testid="import-pytorch-apply" disabled={!ready} onClick={apply}>
            Replace the network and calculate
          </button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
