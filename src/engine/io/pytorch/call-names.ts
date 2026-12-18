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
  alexnet: 'AlexNet', vgg16: 'VGG-16', googlenet: 'GoogLeNet', resnet18: 'ResNet-18',
  resnet50: 'ResNet-50', resnext50_32x4d: 'ResNeXt-50 32×4d', mobilenet_v2: 'MobileNetV2',
  efficientnet_b0: 'EfficientNet-B0', fasterrcnn_resnet50_fpn: 'Faster R-CNN',
  retinanet_resnet50_fpn: 'RetinaNet', maskrcnn_resnet50_fpn: 'Mask R-CNN',
}

export function visionFactoryReason(fn: string) {
  const name = fn.match(/^(?:torchvision\.)?models\.(?:detection\.)?(\w+)$/)?.[1]
  if (!name || !Object.hasOwn(VISION_FACTORIES, name)) return
  return `Torchvision factory "${fn}" builds a complete model whose defaults and internal graph cannot be read from the pasted call. Load the ${VISION_FACTORIES[name]} preset from Presets.`
}
