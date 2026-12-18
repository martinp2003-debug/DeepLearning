import type { WorkedExample } from './types'

export const examples: WorkedExample[] = [
  {
    presetId: 'reference-cnn',
    title: 'Is it a cat?',
    input: {
      kind: 'image',
      description: 'A batch of 16 colour photos, 128×128 pixels each. Think of one of them as a photo of a cat: 3 channels (red, green, blue) of 128×128 numbers.',
    },
    steps: [
      { layerId: 'c1', text: '64 different 7×7 filters slide over the photo. Each one lights up where it finds its pattern: an edge, a colour blob, a stripe of fur. Padding 3 keeps the size at 128×128, so we now have 64 maps.' },
      { layerId: 'p1', text: 'Max pooling keeps the strongest answer in each 2×2 square: the maps shrink to 64×64 but still say "there was an edge around here".' },
      { layerId: 'c2', text: '32 filters of 5×5 combine those 64 maps: edges become corners, eyes, ear tips. No padding, so 4 pixels are lost on each axis (64 → 60).' },
      { layerId: 'p2', text: 'Pooling again: 30×30. Each value now "sees" a larger part of the original photo.' },
      { layerId: 'c3', text: '16 filters of 3×3 look for even bigger parts, such as a whole cat face (30 → 28).' },
      { layerId: 'p3', text: 'Last pooling: 16 maps of 14×14 that summarise the whole photo.' },
      { layerId: 'f', text: 'Flatten lines the 16×14×14 numbers up into one vector of 3 136 values per photo. The spatial layout is gone: from here on, only "what" matters.' },
      { layerId: 'l1', text: 'A fully connected layer mixes all 3 136 clues into 512 higher-level features. This single layer holds 96 % of the parameters of the network.' },
      { layerId: 'l2', text: 'The last layer turns those 512 features into 10 scores, one per class (cat, dog, car…).' },
    ],
    output: 'For each of the 16 photos, 10 scores. After a softmax they become probabilities: the photo of the cat should get its highest score on "cat".',
  },
]
