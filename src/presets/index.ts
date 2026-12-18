import type { Preset } from './types'
import { referenceCnn, lenet5, mlp } from './classic'
import { bilstm, transformerFull } from './sequences'
import { visionPresets } from './vision'
import { generativePresets } from './generative'

export { PRESET_GROUPS, type PresetGroup, type Preset } from './types'
export { referenceCnn, lenet5, mlp } from './classic'
export { bilstm, transformerFull } from './sequences'

export const presets: Preset[] = [
  { id: 'reference-cnn', name: 'Reference CNN', group: 'Classification', description: 'A small image classifier, and a good place to start. Three convolutions detect larger and larger patterns, pooling shrinks the maps, and two linear layers choose between 10 classes. It has 1 676 602 parameters, 96 % of them in the first linear layer. Insert AdaptiveAvgPool2d with output_size=1 before Flatten to reduce the first Linear input from 3 136 to 16 and its parameters from 1 606 144 to 8 704.', architecture: referenceCnn },
  { id: 'lenet5', name: 'LeNet-5', group: 'Classification', description: 'One of the first convolutional networks (1998), made to read handwritten digits. Two convolutions find strokes and curves, then three linear layers decide. It uses tanh and average pooling, the habits of its time, and has 61 706 parameters.', architecture: lenet5 },
  { id: 'mlp', name: 'MLP', group: 'Classification', description: 'A network with only linear layers, for 28×28 digits unrolled into 784 numbers. Every neuron reads all the pixels, so it ignores which ones are neighbours. Compare its 235 146 parameters with the 61 706 of LeNet-5.', architecture: mlp },
  { id: 'bilstm', name: 'Bidirectional LSTM', group: 'Sequences', description: 'Decides whether a text is positive or negative. One LSTM reads it from left to right and another from right to left, so each word is understood with what comes before and after. Most of the parameters are in the table of word vectors. Try num_layers=2 and open Inside. The second layer receives 128 features from both directions of the first layer. Set bidirectional=false to see that width drop to 64.', architecture: bilstm },
  { id: 'transformer-full', name: 'Transformer (encoder–decoder)', group: 'Transformers', description: 'Translates a sentence: 3 encoder layers read the source, then 3 decoder layers write the target while consulting it. The positional encoding gives the model the word order. The target embedding arrives separately and is excluded from the count. The encoder sees all source tokens. The decoder sees earlier target tokens and attends to the source. Try TransformerEncoder with a per-token head for BERT-style context, or TransformerDecoder with cross_attention=false and a vocabulary head for GPT-style next-token prediction.', architecture: transformerFull },
  ...visionPresets,
  ...generativePresets,
]
