import { int, halfImage } from '../vision-graph'
import type { Shape, ExplainStep } from '../../types'
import { n } from '../../tex'

export const pyramidParams = [
  int('first_level', 2, 2, 'Level of the input map, the finest of the pyramid. Level l is 2^l times smaller than the image, so level 2 is 4 times smaller.'),
  { ...int('levels', 5, 1, 'Number of pyramid maps to process, counting the input. Each one is half as large as the previous one. All share the same weights, so parameters do not change.'), max: 6 },
]

export const anchorsParam = (value: number) => int('anchors_per_location', value, 1, 'Number of reference boxes (anchors) placed at each position, with different shapes or sizes. The network corrects them rather than drawing boxes from nothing.')

export function pyramid(input: Shape, first: number, levels: number) {
  let shape = input
  return Array.from({ length: levels }, (_, i) => {
    const name = `P${first + i}`
    const feature = { name, shape }
    shape = halfImage(shape)
    return feature
  })
}

export function anchorSteps(maps: ReturnType<typeof pyramid>, anchors: number): ExplainStep[] {
  const areas = maps.map(({ shape: [, , h, w] }) => h * w)
  return [
    { label: 'Number A of reference boxes (anchors) at each position', formula: 'A', result: n(anchors) },
    { label: 'Total anchors per image', formula: 'A\\sum_l H_l W_l', substitution: `${n(anchors)}\\left(${areas.map(n).join('+')}\\right)`, result: n(anchors * areas.reduce((a, b) => a + b, 0)) },
  ]
}
