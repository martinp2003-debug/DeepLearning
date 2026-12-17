import type { RunResult } from '@/engine'

export interface Network3DProps {
  result: RunResult
  theme: 'light' | 'dark'
  selectedId: string | null
  onSelect: (layerId: string) => void
}

/** Placeholder: replaced by the 3D worker. */
export default function Network3D(_props: Network3DProps) {
  return <div className="p-4">Vue 3D</div>
}
