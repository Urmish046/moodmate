"""MobileNetV2 (ImageNet pretrained) with a 7-class emotion head."""
import torch.nn as nn
from torchvision import models


def build_mobilenet_v2(num_classes=7, pretrained=True, dropout=0.2):
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v2(weights=weights)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.last_channel, num_classes))
    return m


def set_backbone_trainable(m, flag: bool):
    for p in m.features.parameters():
        p.requires_grad = flag