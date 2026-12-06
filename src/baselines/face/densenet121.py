"""Baseline 4: DenseNet-121 (Paper 4, Qian et al. 2025; Lab 4 IAE-Net backbone)."""
import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights


def build_densenet121(num_classes=7, pretrained=True):
    w = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = densenet121(weights=w)
    model.classifier = nn.Linear(1024, num_classes)
    return model


def set_backbone_trainable(model, trainable: bool):
    for p in model.features.parameters():
        p.requires_grad = trainable
