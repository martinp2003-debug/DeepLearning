import { lazy, Suspense } from 'react'

const Renderer = lazy(() => import('./TexRenderer'))

export function Tex(props: { tex: string; display?: boolean }) {
  return (
    <Suspense fallback={<span aria-hidden>…</span>}>
      <Renderer {...props} />
    </Suspense>
  )
}
