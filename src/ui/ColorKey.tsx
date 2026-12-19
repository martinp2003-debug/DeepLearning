import { Popover } from '@base-ui/react/popover'
import { Palette } from 'lucide-react'
import { ROLES } from './palette'

/** The colour code, on demand: the same in every view. */
export function ColorKey() {
  return (
    <Popover.Root>
      <Popover.Trigger className="btn-ghost size-7" aria-label="What the colours mean" title="What the colours mean" data-testid="color-key-button">
        <Palette className="size-4" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner sideOffset={6} align="start" className="z-50">
          <Popover.Popup className="sketch-pop w-80 bg-popover p-3 text-popover-foreground outline-none" data-testid="color-key">
            <Popover.Title className="mb-2 font-hand text-[17px] leading-none">What the colours mean</Popover.Title>
            <ul className="space-y-1.5 text-[12px]">
              {Object.entries(ROLES).map(([role, { color, name }]) => (
                <li key={role} className={`flex items-center gap-2 ${role === 'loss' ? 'border-b border-dashed border-border pb-2' : ''}`}>
                  <span aria-hidden className="size-3.5 shrink-0 rounded-[3px_4px_3px_5px] border border-black/30" style={{ background: color }} />
                  {name}
                  {role === 'open' && <span aria-hidden className="text-primary">↗</span>}
                </li>
              ))}
            </ul>
            <div className="mt-2 border-t border-dashed border-border pt-2 text-[12px]">
              <p>3D shapes omit the batch. Box sizes are compressed to fit.</p>
              <p>Images show channels × height × width. Channels run along the chain, except for U-Net’s rotated preview. Sequences show positions × features, mapped to depth and height.</p>
              <p>Highlighted windows show one representative input patch and output position. Small patches are enlarged for visibility.</p>
            </div>
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  )
}
