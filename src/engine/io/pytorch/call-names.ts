/** Recognize PyTorch call names and supply diagnostics for named unsupported calls. */

export const KNOWN_UNSUPPORTED: Record<string, string> = {
  InstanceNorm1d: 'only the 2D variant exists in the app.',
  InstanceNorm3d: 'only the 2D variant exists in the app.',
  PixelShuffle: 'sub-pixel upsampling is not in the app: use Upsample or ConvTranspose2d.',
  ConvTranspose1d: 'only the 2D variant exists in the app.',
  ConvTranspose3d: 'only the 2D variant exists in the app.',
}

/** Classes of generative code bases that the app models as one layer of its own. */
export const GENERATIVE_HINTS: Record<string, string> = {
  UNet2DModel: 'UNet2D',
  UNet2DConditionModel: 'UNet2D',
  ControlNetModel: 'ControlNet',
  DiTBlock: 'DiTBlock',
  PatchEmbed: 'PatchEmbed',
  FinalLayer: 'DiTFinalLayer',
  VectorQuantizer: 'VectorQuantizer',
  SynthesisLayer: 'StyleBlock',
  ToRGBLayer: 'ModulatedConv2d',
}

export const SUSPICIOUS = new Set([
  '__import__', 'eval', 'exec', 'compile', 'open', 'os', 'subprocess', 'system', 'popen', 'globals', 'locals',
  'getattr', 'setattr', 'importlib', 'builtins', 'breakpoint', 'sys', 'shutil', 'pickle',
])

export function dangerousRoot(name: string | undefined): string | null {
  if (!name) return null
  const parts = name.split('.')
  return parts.find((p) => SUSPICIOUS.has(p)) ?? null
}
export const dangerReason = (n: string) => `Potentially dangerous call "${n}": ignored, this code is never executed.`

export function stripNn(fn: string): { cls: string; qualified: boolean } {
  for (const pre of ['torch.nn.modules.', 'torch.nn.', 'nn.']) {
    if (fn.startsWith(pre)) return { cls: fn.slice(pre.length), qualified: true }
  }
  return { cls: fn, qualified: false }
}

const VISION_FACTORIES: Record<string, string> = {
  googlenet: 'Load the GoogLeNet preset from Presets.',
  resnet18: 'Load the ResNet-18 preset from Presets.',
  resnet50: 'Load the ResNet-50 preset from Presets.',
  efficientnet_b0: 'Load the EfficientNet-B0 preset from Presets.',
  retinanet_resnet50_fpn: 'Load the RetinaNet preset from Presets.',
  maskrcnn_resnet50_fpn: 'Load the Mask R-CNN preset from Presets.',
  fasterrcnn_resnet50_fpn: 'Load the Mask R-CNN preset from Presets and set mask=false in RoI Heads.',
}

const VISION_FACTORIES_WITHOUT_PRESET = new Set(['alexnet', 'vgg16', 'resnext50_32x4d', 'mobilenet_v2'])

export function visionFactoryReason(fn: string) {
  const name = fn.match(/^(?:torchvision\.)?models\.(?:detection\.)?(\w+)$/)?.[1]
  if (!name) return
  const hint = Object.hasOwn(VISION_FACTORIES, name)
    ? VISION_FACTORIES[name]
    : VISION_FACTORIES_WITHOUT_PRESET.has(name) ? 'Paste explicit layer definitions to import this model.' : undefined
  if (!hint) return
  return `Torchvision factory "${fn}" builds a complete model whose defaults and internal graph cannot be read from the pasted call. ${hint}`
}
