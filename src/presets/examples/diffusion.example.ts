import type { WorkedExample } from './types'
import { ditSExample, ditXlExample } from './diffusion/dit.example'
import { sdExample, controlnetExample } from './diffusion/latent.example'

export const examples: WorkedExample[] = [ditSExample, ditXlExample, sdExample, controlnetExample]
