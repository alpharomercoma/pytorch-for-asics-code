"""ResNet-50 for ImageNet-1K (standard torchvision architecture).

Uses the unmodified torchvision ResNet-50: 7x7 conv stride-2, maxpool,
four stages of bottleneck blocks [3, 4, 6, 3], global avgpool, 1000-class FC.

Total parameters: ~25.6M
Expected accuracy: ~76-77% top-1 (90-epoch baseline with cosine LR)
"""

import torch
import torchvision.models as models

NUM_CLASSES = 1000


def resnet50_imagenet():
    """Create a standard ResNet-50 with random initialization."""
    return models.resnet50(weights=None, num_classes=NUM_CLASSES)


def verify_model():
    """Print model stats for sanity checking across environments."""
    torch.manual_seed(42)
    model = resnet50_imagenet()
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model: ResNet-50")
    print(f"Parameters: {param_count:,}")

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    print(f"Input shape:  {tuple(x.shape)}")
    print(f"Output shape: {tuple(out.shape)}")
    print(f"Output sum:   {out.sum().item():.6f}")


if __name__ == "__main__":
    verify_model()
