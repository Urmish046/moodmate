"""Lab 4 (Member C): DenseNet-121 + multi-scale dilated residual block + CBAM, with toggle flags.

Tensor flow for input (B, 3, 96, 96):
  stem (conv0..denseblock3)        -> (B, 1024, 6, 6)
  MultiScaleDilatedBlock (+skip)   -> (B, 1024, 6, 6)
  tail (transition3,denseblock4,norm5) -> (B, 1024, 3, 3)
  ReLU, CBAM                       -> (B, 1024, 3, 3)
  GlobalAvgPool, Dropout, Linear   -> (B, 1024) -> (B, num_classes)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121, DenseNet121_Weights


class ChannelAttention(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(ch, ch // reduction), nn.ReLU(inplace=True),
                                 nn.Linear(ch // reduction, ch))

    def forward(self, x):
        a = self.mlp(x.mean(dim=(2, 3))) + self.mlp(x.amax(dim=(2, 3)))
        return x * torch.sigmoid(a)[:, :, None, None]


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        s = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(s))


class CBAM(nn.Module):
    """Channel attention then spatial attention (Woo et al., 2018)."""
    def __init__(self, ch, reduction=16, k=7):
        super().__init__()
        self.ca, self.sa = ChannelAttention(ch, reduction), SpatialAttention(k)

    def forward(self, x):
        return self.sa(self.ca(x))


class MultiScaleDilatedBlock(nn.Module):
    """1x1 reduce -> parallel 3x3 convs with dilation 1/2/3 -> concat -> 1x1 expand.
    With residual=True the output is x + f(x); the last BN is zero-initialised so the block
    starts as an identity and does not disturb the pretrained DenseNet features."""
    def __init__(self, ch=1024, mid=256, branch=64, dilations=(1, 2, 3), residual=True):
        super().__init__()
        self.residual = residual
        self.reduce = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(mid, branch, 3, padding=d, dilation=d, bias=False),
                          nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
            for d in dilations])
        self.fuse = nn.Sequential(nn.Conv2d(branch * len(dilations), ch, 1, bias=False), nn.BatchNorm2d(ch))
        if residual:
            nn.init.zeros_(self.fuse[1].weight)

    def forward(self, x):
        y = self.reduce(x)
        y = torch.cat([b(y) for b in self.branches], dim=1)
        y = self.fuse(y)
        return x + y if self.residual else y


class ProposedFaceNet(nn.Module):
    def __init__(self, num_classes=7, pretrained=True, use_cbam=True, use_multiscale=True,
                 use_residual=True, dropout=0.3):
        super().__init__()
        self.cfg = dict(num_classes=num_classes, use_cbam=use_cbam, use_multiscale=use_multiscale,
                        use_residual=use_residual, dropout=dropout)
        base = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        layers = list(base.features.children())
        names = [n for n, _ in base.features.named_children()]
        cut = names.index("denseblock3") + 1
        self.stem = nn.Sequential(*layers[:cut])      # -> (B, 1024, 6, 6) for 96x96 input
        self.tail = nn.Sequential(*layers[cut:])      # transition3, denseblock4, norm5 -> (B, 1024, 3, 3)
        self.ms = MultiScaleDilatedBlock(1024, residual=use_residual) if use_multiscale else nn.Identity()
        self.cbam = CBAM(1024) if use_cbam else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):                              # returns logits (B, num_classes)
        x = self.ms(self.stem(x))
        x = F.relu(self.tail(x))
        x = self.cbam(x)
        return self.fc(self.drop(self.pool(x).flatten(1)))

    @torch.no_grad()
    def trace(self, x):
        """(layer name, output shape) list for the architecture diagram. Call in eval mode."""
        rows = [("input", tuple(x.shape))]
        x = self.stem(x);              rows.append(("DenseNet stem (conv0..denseblock3)", tuple(x.shape)))
        if self.cfg["use_multiscale"]:
            x = self.ms(x);            rows.append(("MultiScaleDilatedBlock (+skip)", tuple(x.shape)))
        x = F.relu(self.tail(x));      rows.append(("transition3+denseblock4+norm5+ReLU", tuple(x.shape)))
        if self.cfg["use_cbam"]:
            x = self.cbam(x);          rows.append(("CBAM", tuple(x.shape)))
        x = self.pool(x).flatten(1);   rows.append(("GlobalAvgPool", tuple(x.shape)))
        x = self.fc(self.drop(x));     rows.append(("Linear -> logits", tuple(x.shape)))
        return rows


def build_proposed_face_model(num_classes=7, pretrained=True, use_cbam=True, use_multiscale=True,
                              use_residual=True, dropout=0.3):
    return ProposedFaceNet(num_classes, pretrained, use_cbam, use_multiscale, use_residual, dropout)


def set_backbone_trainable(model, trainable: bool):
    """Freeze/unfreeze only the pretrained DenseNet parts; new modules (ms, cbam, fc) always train."""
    for p in list(model.stem.parameters()) + list(model.tail.parameters()):
        p.requires_grad = trainable
