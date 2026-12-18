import { subscriptRuns } from '../text'

/** "h_{t-1}" → h<sub>t-1</sub>, "h_t^(0)" → h<sub>t</sub><sup>(0)</sup> */
export function RichLabel({ label }: { label: string }) {
  return (
    <>
      {subscriptRuns(label).map((r, i) =>
        r.sub ? <sub key={i}>{r.text}</sub> : r.sup ? <sup key={i}>{r.text}</sup> : <span key={i}>{r.text}</span>,
      )}
    </>
  )
}
