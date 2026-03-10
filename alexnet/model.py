from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LRN(nn.Module):
    """Across-channel Local Response Normalization used in AlexNet."""

    def __init__(self, size: int = 5, alpha: float = 1e-4, beta: float = 0.75, k: float = 2.0) -> None:
        super().__init__()
        if size % 2 == 0:
            raise ValueError("LRN size must be odd.")
        self.size = size
        self.alpha = alpha
        self.beta = beta
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use 3D average pooling over channel axis to efficiently compute
        # sum_{j in local channels} x_j^2 / n.
        squared = x.pow(2).unsqueeze(1)  # (N, 1, C, H, W)
        pooled = F.avg_pool3d(
            squared,
            kernel_size=(self.size, 1, 1),
            stride=1,
            padding=(self.size // 2, 0, 0),
        ).squeeze(1)
        scale = (self.k + self.alpha * pooled).pow(self.beta)
        return x / scale


class AlexNet2012SingleGPU(nn.Module):
    """
    AlexNet-style model for ImageNet training on a single GPU.
    This version removes the original 2-GPU channel split (no grouped convs).
    """

    def __init__(self, num_classes: int = 1000, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2),  # conv1
            nn.ReLU(inplace=True),
            LRN(size=5, alpha=1e-4, beta=0.75, k=2.0),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),  # conv2
            nn.ReLU(inplace=True),
            LRN(size=5, alpha=1e-4, beta=0.75, k=2.0),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),  # conv3
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),  # conv4
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),  # conv5
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256 * 6 * 6, 4096),  # fc6
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),  # fc7
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),  # fc8
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        # Original AlexNet initializes some layers with bias=1.
        special_conv_indices = [4, 10, 12]  # conv2, conv4, conv5
        for index in special_conv_indices:
            layer = self.features[index]
            if isinstance(layer, nn.Conv2d) and layer.bias is not None:
                nn.init.constant_(layer.bias, 1.0)

        fc6 = self.classifier[1]
        fc7 = self.classifier[4]
        if isinstance(fc6, nn.Linear):
            nn.init.constant_(fc6.bias, 1.0)
        if isinstance(fc7, nn.Linear):
            nn.init.constant_(fc7.bias, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# Backward-compatible alias.
AlexNet2012 = AlexNet2012SingleGPU
