"""Generate vision preset fixtures from torchvision and three small paper-model twins."""

import json
from collections import OrderedDict
from pathlib import Path

import torch
import torchvision as tv
from torch import nn
from torchvision.ops import FeaturePyramidNetwork, SqueezeExcitation, roi_align
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool


class SEBottleneck(tv.models.resnet.Bottleneck):
    """Torchvision stride placement with the SE-ResNet gate before residual addition."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = self.conv3.out_channels
        self.se = SqueezeExcitation(channels, channels // 16)

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        y = self.se(self.bn3(self.conv3(y)))
        shortcut = x if self.downsample is None else self.downsample(x)
        return self.relu(y + shortcut)


class YOLOv1(nn.Module):
    """Redmon et al., Figure 3. Convolution and affine layers use bias."""

    def __init__(self):
        super().__init__()
        layout = [
            (64, 7, 2), "pool", (192, 3, 1), "pool",
            (128, 1, 1), (256, 3, 1), (256, 1, 1), (512, 3, 1), "pool",
            *[(256, 1, 1), (512, 3, 1)] * 4, (512, 1, 1), (1024, 3, 1), "pool",
            *[(512, 1, 1), (1024, 3, 1)] * 2,
            (1024, 3, 1), (1024, 3, 2), (1024, 3, 1), (1024, 3, 1),
        ]
        layers, channels = [], 3
        for layer in layout:
            if layer == "pool":
                layers.append(nn.MaxPool2d(2))
            else:
                out, kernel, stride = layer
                layers.extend([nn.Conv2d(channels, out, kernel, stride, kernel // 2), nn.LeakyReLU(0.1)])
                channels = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(1024 * 49, 4096), nn.LeakyReLU(0.1),
                                  nn.Dropout(0.5), nn.Linear(4096, 49 * 30), nn.Unflatten(1, (7, 7, 30)))

    def forward(self, x):
        return self.head(self.features(x))


class UNet2015(nn.Module):
    """Ronneberger et al., Figure 1. Center-crop before joining the two paths."""

    def __init__(self):
        super().__init__()

        def double_conv(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3), nn.ReLU(), nn.Conv2d(cout, cout, 3), nn.ReLU())

        channels = (64, 128, 256, 512, 1024)
        self.encoder = nn.ModuleList(double_conv(i, o) for i, o in zip((1, *channels), channels))
        self.up = nn.ModuleList(nn.ConvTranspose2d(i, o, 2, stride=2) for i, o in zip(channels[:0:-1], channels[-2::-1]))
        self.decoder = nn.ModuleList(double_conv(2 * c, c) for c in channels[-2::-1])
        self.final = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        skips = []
        for block in self.encoder[:-1]:
            x = block(x)
            skips.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.encoder[-1](x)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = up(x)
            h, w = x.shape[-2:]
            top, left = (skip.shape[-2] - h) // 2, (skip.shape[-1] - w) // 2
            x = block(torch.cat((x, skip[..., top:top + h, left:left + w]), dim=1))
        return self.final(x)


def count(module):
    """Parameters and running stats use the same convention as torch_ref.py."""
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in module.parameters() if not p.requires_grad)
    buffers = sum(b.numel() for name, b in module.named_buffers() if not name.endswith("num_batches_tracked"))
    return trainable, frozen, buffers


def entry(module, x):
    trainable, frozen, buffers = count(module)
    return {"output": list(x.shape), "trainable": trainable, "nonTrainable": frozen + buffers}


def pack(reference, input_shape, model, layers, auxiliaries=None):
    trainable, frozen, buffers = count(model)
    assert sum(layer["trainable"] for layer in layers) == trainable
    assert sum(layer["nonTrainable"] for layer in layers) == frozen + buffers
    return {
        "reference": reference, "input": input_shape, "output": layers[-1]["output"],
        "parameters": trainable + frozen, "trainable": trainable, "buffers": buffers,
        "layers": layers, "auxiliaries": auxiliaries or {},
    }


def chain(reference, input_shape, model, modules):
    x = torch.empty(input_shape)
    layers = []
    for module in modules:
        x = module(x)
        layers.append(entry(module, x))
    assert model(x.new_empty(input_shape)).shape == x.shape
    return pack(reference, input_shape, model, layers)


def stem(model):
    return [model.conv1, model.bn1, model.relu, model.maxpool]


def resnet_chain(model):
    return [*stem(model), *model.layer1, *model.layer2, *model.layer3, *model.layer4,
            model.avgpool, nn.Flatten(), model.fc]


def googlenet_chain(model):
    def expand(block):
        return [block.conv, block.bn, nn.ReLU()]

    return [
        *expand(model.conv1), model.maxpool1, *expand(model.conv2), *expand(model.conv3), model.maxpool2,
        model.inception3a, model.inception3b, model.maxpool3,
        model.inception4a, model.inception4b, model.inception4c, model.inception4d, model.inception4e, model.maxpool4,
        model.inception5a, model.inception5b, model.avgpool, nn.Flatten(), model.dropout, model.fc,
    ]


def mobile_chain(model, efficient):
    features = list(model.features)
    blocks = [block for stage in features[1:-1] for block in stage] if efficient else features[1:-1]
    return [*features[0], *blocks, *features[-1], nn.AdaptiveAvgPool2d(1), nn.Flatten(), *model.classifier]


def detector(name, model, retina=False, mask=False):
    """Execute the actual backbone/FPN and dense heads. Isolate ROI heads from proposal selection."""
    body, fpn = model.backbone.body, model.backbone.fpn
    image = [1, 3, 800, 800]
    x = torch.empty(image)
    layers = []
    for module in [*stem(body), *body.layer1]:
        x = module(x)
        layers.append(entry(module, x))
    c3 = body.layer2(x)
    c4 = body.layer3(c3)
    c5 = body.layer4(c4)
    taps = OrderedDict((str(i), tap) for i, tap in enumerate(([x] if not retina else []) + [c3, c4, c5]))
    maps = list(fpn(taps).values())
    finest = maps[0]
    layers.append(entry(nn.ModuleList([body.layer2, body.layer3, body.layer4, fpn]), finest))
    first = 3 if retina else 2
    aux = {"fpn": {f"p{i}": list(t.shape) for i, t in enumerate(maps, first)}}
    if retina:
        output = model.head(maps)
        cls, box = output["cls_logits"], output["bbox_regression"]
        anchors = model.head.classification_head.num_anchors
        classes = model.head.classification_head.num_classes
        sizes = [t.shape[-2] * t.shape[-1] * anchors for t in maps]
        cls_maps = [y.reshape(1, t.shape[2], t.shape[3], -1).permute(0, 3, 1, 2) for y, t in zip(cls.split(sizes, dim=1), maps)]
        box_maps = [y.reshape(1, t.shape[2], t.shape[3], -1).permute(0, 3, 1, 2) for y, t in zip(box.split(sizes, dim=1), maps)]
        layers.append(entry(model.head, cls_maps[0]))
        aux["retina_head"] = {
            **{f"P{i}_cls": list(t.shape) for i, t in enumerate(cls_maps, first)},
            **{f"P{i}_box": list(t.shape) for i, t in enumerate(box_maps, first)},
            "all_cls": list(cls.shape), "all_box": list(box.shape),
        }
    else:
        scores, deltas = model.rpn.head(maps)
        layers.append(entry(model.rpn, finest))
        aux["rpn"] = {
            **{f"P{i}_cls": list(t.shape) for i, t in enumerate(scores, first)},
            **{f"P{i}_box": list(t.shape) for i, t in enumerate(deltas, first)},
        }
        # RoIAlign needs real coordinates. Verify one sampled crop, then use its shape on meta
        # for the fixed 1,000-RoI head. Proposal selection and NMS are data-dependent.
        heads = model.roi_heads
        feature = torch.zeros((1, 256, 16, 16), device="cpu")
        boxes = torch.tensor([[0.0, 1.0, 2.0, 10.0, 12.0]], device="cpu")
        crops = roi_align(feature, boxes, heads.box_roi_pool.output_size)
        logits, box_deltas = heads.box_predictor(heads.box_head(torch.empty(1000, *crops.shape[1:])))
        logits = logits.unsqueeze(0)
        layers.append(entry(heads, logits))
        aux["roi_heads"] = {
            "crop": [1, 1000, *crops.shape[1:]], "class": list(logits.shape),
            "box_output": list(box_deltas.reshape(1, 1000, -1, 4).shape),
        }
        if mask:
            crops = roi_align(feature, boxes, heads.mask_roi_pool.output_size)
            masks = heads.mask_predictor(heads.mask_head(torch.empty(1000, *crops.shape[1:])))
            aux["roi_heads"]["mask"] = list(masks.unsqueeze(0).shape)
    return pack(name, image, model, layers, aux)


def standalone_fpn():
    model = FeaturePyramidNetwork([256, 512, 1024, 2048], 256, extra_blocks=LastLevelMaxPool())
    taps = OrderedDict((str(i), torch.empty(1, 256 * 2 ** i, s, s)) for i, s in enumerate([200, 100, 50, 25]))
    maps = list(model(taps).values())
    aux = {"fpn": {f"p{i}": list(t.shape) for i, t in enumerate(maps, 2)}}
    return pack("torchvision.ops.FeaturePyramidNetwork", list(taps["0"].shape), model, [entry(model, maps[0])], aux)


@torch.no_grad()
def build():
    cases = {}
    image = [1, 3, 224, 224]
    with torch.device("meta"):
        for key in ["alexnet", "vgg16"]:
            model = getattr(tv.models, key)(weights=None).eval()
            cases[key] = chain(f"torchvision.models.{key}", image, model,
                               [*model.features, model.avgpool, nn.Flatten(), *model.classifier])
        model = tv.models.googlenet(weights=None, aux_logits=False, init_weights=False).eval()
        cases["googlenet"] = chain("torchvision.models.googlenet(aux_logits=False)", image, model, googlenet_chain(model))
        for key, name in [("resnet18", "resnet18"), ("resnet50", "resnet50"), ("resnext50-32x4d", "resnext50_32x4d")]:
            model = getattr(tv.models, name)(weights=None).eval()
            cases[key] = chain(f"torchvision.models.{name}", image, model, resnet_chain(model))
        model = tv.models.resnet.ResNet(SEBottleneck, [3, 4, 6, 3]).eval()
        cases["se-resnet50"] = chain("PyTorch SE-ResNet-50 twin", image, model, resnet_chain(model))
        for key, name in [("mobilenet-v2", "mobilenet_v2"), ("efficientnet-b0", "efficientnet_b0")]:
            model = getattr(tv.models, name)(weights=None).eval()
            cases[key] = chain(f"torchvision.models.{name}", image, model, mobile_chain(model, name == "efficientnet_b0"))
        for key, name in [
            ("faster-rcnn", "fasterrcnn_resnet50_fpn"),
            ("retinanet", "retinanet_resnet50_fpn"),
            ("mask-rcnn", "maskrcnn_resnet50_fpn"),
        ]:
            model = getattr(tv.models.detection, name)(weights=None, weights_backbone=None).eval()
            cases[key] = detector(f"torchvision.models.detection.{name}", model, key == "retinanet", key == "mask-rcnn")
        cases["fpn"] = standalone_fpn()
        model = YOLOv1().eval()
        cases["yolov1"] = chain("PyTorch YOLOv1 paper twin", [1, 3, 448, 448], model, [*model.features, model.head])
        model = UNet2015().eval()
        cases["unet-2015"] = chain("PyTorch U-Net 2015 paper twin", [1, 1, 572, 572], model, [model])
    return cases


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "torch-vision.json"
    cases = build()
    path.write_text(json.dumps({"torch": torch.__version__, "torchvision": tv.__version__, "cases": cases}, indent=1) + "\n")
    print(f"{len(cases)} cases written to {path}")
