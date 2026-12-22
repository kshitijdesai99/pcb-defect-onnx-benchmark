"""Compact, quantization-friendly Depthwise-Separable Residual CNN for PCB inspection."""

from __future__ import annotations

import torch
from torch import nn


class DepthwiseSeparableBlock(nn.Module):
    """Quantization-friendly depthwise-separable conv block (pure Conv+BN+ReLU)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_ch,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.dw_act = nn.ReLU(inplace=False)

        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.out_act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dw_act(self.dw_bn(self.dw(x)))
        out = self.pw_bn(self.pw(out))
        if self.use_residual:
            out = out + x
        return self.out_act(out)


class PCBInspectNet(nn.Module):
    """Edge-ready reference-compared inspection CNN (~215K params).

    Takes 3-channel [template, test, |test - template|] 64x64 tiles and predicts
    7 logits: 0=OK, 1=open, 2=short, 3=mousebite, 4=spur, 5=copper, 6=pin-hole.
    Uses standard Conv2d + BatchNorm2d + ReLU exclusively for clean Conv-BN fusion
    and minimal accuracy degradation under INT8 Post-Training Quantization.
    """

    def __init__(
        self,
        base_channels: int = 32,
        num_classes: int = 7,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 6
        c5 = base_channels * 8

        self.stem = nn.Sequential(
            # Keep stride=1 at 64x64 to preserve 4x4 px pin-holes and fine spurs
            nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=False),
            DepthwiseSeparableBlock(c1, c1, stride=2),  # 32x32
        )
        self.stage1 = nn.Sequential(
            DepthwiseSeparableBlock(c1, c2, stride=2),  # 16x16
            DepthwiseSeparableBlock(c2, c2, stride=1),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableBlock(c2, c3, stride=2),  # 8x8
            DepthwiseSeparableBlock(c3, c3, stride=1),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableBlock(c3, c4, stride=2),  # 4x4
            DepthwiseSeparableBlock(c4, c4, stride=1),
        )
        self.stage4 = DepthwiseSeparableBlock(c4, c5, stride=1)  # 4x4

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(c5, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
