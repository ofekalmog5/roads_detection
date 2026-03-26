from __future__ import annotations

import torch
import torch.nn as nn
from typing import cast
from torchvision.models.segmentation import deeplabv3_resnet50, deeplabv3_resnet101

from .model import UNet


def _best_group_count(num_channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if num_channels % groups == 0:
            return groups
    return 1


def _replace_bn_with_gn(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            groups = _best_group_count(child.num_features)
            gn = nn.GroupNorm(num_groups=groups, num_channels=child.num_features, affine=True)
            setattr(module, name, gn)
        else:
            _replace_bn_with_gn(child)


def build_model(model_name: str, pretrained_backbone: bool = False) -> nn.Module:
    name = model_name.lower()

    if name == "unet":
        return UNet()

    if name in ("deeplabv3_resnet50", "deeplabv3_resnet101"):
        # Don't download weights during prediction - they should be in the checkpoint
        # Only use pretrained weights if explicitly requested during training
        builder = deeplabv3_resnet50 if name == "deeplabv3_resnet50" else deeplabv3_resnet101
        try:
            if name == "deeplabv3_resnet50":
                from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
                weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained_backbone else None
            else:
                from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights
                weights = DeepLabV3_ResNet101_Weights.DEFAULT if pretrained_backbone else None
            model = builder(weights=weights)
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}. Loading untrained model.")
            model = builder(weights=None)

        classifier = cast(nn.Sequential, model.classifier)
        in_channels = cast(nn.Conv2d, classifier[-1]).in_channels
        classifier[-1] = nn.Conv2d(in_channels, 1, kernel_size=1)

        if model.aux_classifier is not None:
            aux_classifier = cast(nn.Sequential, model.aux_classifier)
            aux_in_channels = cast(nn.Conv2d, aux_classifier[-1]).in_channels
            aux_classifier[-1] = nn.Conv2d(aux_in_channels, 1, kernel_size=1)

        _replace_bn_with_gn(model)

        return model

    raise ValueError(f"Unsupported model: {model_name}")


def _set_batchnorm_eval(module: nn.Module) -> None:
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.eval()


def forward_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if model.training and x.size(0) == 1:
        model.apply(_set_batchnorm_eval)

    out = model(x)
    if isinstance(out, dict):
        return out["out"]
    return out


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    backbone = getattr(model, "backbone", None)
    if isinstance(backbone, nn.Module):
        for param in backbone.parameters():
            param.requires_grad = trainable
