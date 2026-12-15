"""
models.py - the two models being compared.

  1. PlantCNN  - the demo CNN from the Exam 2 review slides, trained from
                 scratch (random starting weights). Input: 3 x 64 x 64.
  2. ResNet-18 - pretrained on ImageNet (transfer learning). Its final layer
                 is replaced with a 38-class one, then the whole network is
                 fine-tuned on PlantVillage. Input: 3 x 224 x 224.

The comparison answers: does transfer learning beat a CNN trained from
scratch on this dataset?
"""

import torch.nn as nn
from torchvision import models


# ---------------------------------------------------------------------------
# Model 1: the demo CNN (review slides, "The demo CNN, layer by layer")
# ---------------------------------------------------------------------------

class PlantCNN(nn.Module):
    """Same layers as the lecture's demo CNN, with 3 input channels (color)
    and 38 outputs. Shapes for one batch of B images, written C x H x W:

      Input                        B x   3 x 64 x 64
      Conv 7x7, 64, padding 3      B x  64 x 64 x 64   "same" padding keeps size
      MaxPool2d(2)                 B x  64 x 32 x 32   H and W halve
      Conv 3x3, 128 (x2)           B x 128 x 32 x 32   channels double
      MaxPool2d(2)                 B x 128 x 16 x 16
      Conv 3x3, 256 (x2)           B x 256 x 16 x 16   channels double
      MaxPool2d(2)                 B x 256 x  8 x  8
      Flatten                      B x 16384           256 * 8 * 8
      Linear 128 -> 64 -> 38       B x 38              38 logits (no softmax:
                                                       CrossEntropyLoss does it)

    Output size check, conv layers: (n + 2p - f) / s + 1
      7x7 conv, pad 3: (64 + 6 - 7) / 1 + 1 = 64
      3x3 conv, pad 1: (32 + 2 - 3) / 1 + 1 = 32
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: two 3x3 convs
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: two 3x3 convs
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Fully connected layers at the end, like the slide:
        # Flatten -> Linear 128 -> Linear 64 -> Linear num_classes,
        # with Dropout 0.5 between them (randomly drops neurons during
        # training to reduce overfitting; turned off by model.eval()).
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# Model 2: pretrained ResNet-18 (transfer learning)
# ---------------------------------------------------------------------------

def resnet18_finetune(num_classes: int):
    """ResNet-18 with weights pretrained on ImageNet (1.2M everyday photos).

    ResNet uses residual blocks with skip connections,
    a[l+2] = g(z[l+2] + a[l]), which let deep networks train well
    (review slides, ResNet). Its early layers already detect edges,
    textures and color blobs, so it needs much less training here.

    We swap its final layer: ImageNet has 1000 classes, we have 38.
    """
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, num_classes)  # Linear(512, 38)
    return net


def build_model(name: str, num_classes: int):
    if name == "cnn":
        return PlantCNN(num_classes)
    if name == "resnet":
        return resnet18_finetune(num_classes)
    raise ValueError(f"unknown model '{name}' (use 'cnn' or 'resnet')")


def count_params(net) -> int:
    """Total learnable numbers (weights + biases), like counting in lecture."""
    return sum(p.numel() for p in net.parameters())
