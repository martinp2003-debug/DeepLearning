import type { WorkedExample } from './types'
import { ditSExample } from './diffusion/dit.example'
import { sdExample, controlnetExample } from './diffusion/latent.example'

export const examples: WorkedExample[] = [ditSExample, sdExample, controlnetExample]
