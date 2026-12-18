import type { Preset } from './types'
import { referenceCnn, cnnClassifier, lenet5, mlp } from './classic'
import { lstmStacked, bilstm, transformerEncoder, transformerDecoder, transformerFull, transformerBase } from './sequences'
import { visionPresets } from './vision'
import { generativePresets } from './generative'

export { PRESET_GROUPS, type PresetGroup, type Preset } from './types'
export { referenceCnn, cnnClassifier, lenet5, mlp } from './classic'
export { lstmStacked, bilstm, transformerEncoder, transformerDecoder, transformerFull, transformerBase } from './sequences'

export const presets: Preset[] = [
  { id: 'reference-cnn', name: 'Reference CNN', group: 'Classification', description: 'A small image classifier, and a good place to start. Three convolutions detect larger and larger patterns, pooling shrinks the maps, and two linear layers choose between 10 classes. It has 1 676 602 parameters, 96 % of them in the first linear layer.', architecture: referenceCnn },
  { id: 'cnn-classifier', name: 'CNN classifier', group: 'Classification', description: 'A compact classifier for tiny 32×32 colour photos (CIFAR-10). Each convolution is followed by batch normalization and ReLU. Averaging each channel at the end replaces the usual large linear layer, so it needs only 94 986 parameters.', architecture: cnnClassifier },
  { id: 'lenet5', name: 'LeNet-5', group: 'Classification', description: 'One of the first convolutional networks (1998), made to read handwritten digits. Two convolutions find strokes and curves, then three linear layers decide. It uses tanh and average pooling, the habits of its time, and has 61 706 parameters.', architecture: lenet5 },
  { id: 'mlp', name: 'MLP', group: 'Classification', description: 'A network with only linear layers, for 28×28 digits unrolled into 784 numbers. Every neuron reads all the pixels, so it ignores which ones are neighbours. Compare its 235 146 parameters with the 61 706 of LeNet-5.', architecture: mlp },
  { id: 'lstm-stacked', name: 'Stacked LSTM', group: 'Sequences', description: 'Classifies a sequence of measurements, such as 50 readings from a motion sensor. Two LSTM layers read it step by step, and the last state summarizes the whole recording. A linear layer turns it into 10 scores.', architecture: lstmStacked },
  { id: 'bilstm', name: 'Bidirectional LSTM', group: 'Sequences', description: 'Decides whether a text is positive or negative. One LSTM reads it from left to right and another from right to left, so each word is understood with what comes before and after. Most of the parameters are in the table of word vectors.', architecture: bilstm },
  { id: 'transformer-encoder', name: 'Transformer encoder', group: 'Transformers', description: 'Reads a whole text at once: in two layers, every word looks at all the others to adjust its meaning. A linear layer then gives 2 scores per position. This is the family of BERT.', architecture: transformerEncoder },
  { id: 'transformer-decoder', name: 'Transformer decoder', group: 'Transformers', description: 'Predicts the next word, as GPT does. Each position can only look at the words before it, and the last layer gives one score to each of the 10 000 words of the vocabulary.', architecture: transformerDecoder },
  { id: 'transformer-full', name: 'Transformer (encoder–decoder)', group: 'Transformers', description: 'Translates a sentence: 3 encoder layers read the source, then 3 decoder layers write the target while consulting it. The positional encoding gives the model the word order. The table of target word vectors is a separate input and is not counted.', architecture: transformerFull },
  {
    id: 'transformer-base-vaswani',
    name: 'Transformer base (Vaswani et al., 2017)', group: 'Transformers',
    description: 'The translation model of the paper "Attention Is All You Need": 6 encoder and 6 decoder layers, with vectors of size 512. It has 82 065 544 parameters here. The paper reuses one matrix for the word vectors and the output layer, which would bring this down to 63 084 544.',
    architecture: transformerBase,
  },
  ...visionPresets,
  ...generativePresets,
]
