"""ViT models for ImageNet-1K (DeiT recipe via timm).

Supports ViT-S/16 and ViT-B/16 with stochastic depth (drop_path_rate=0.1),
which is critical for DeiT-style training from scratch.

ViT-S/16: patch 16, 12 layers, 384 dim, 6 heads, MLP 1536.  ~22M params.
           90-epoch DeiT recipe → ~76-77% top-1 (comparable to ResNet-50).
ViT-B/16: patch 16, 12 layers, 768 dim, 12 heads, MLP 3072. ~86M params.
           300-epoch DeiT recipe → ~81% top-1.
"""

import torch
import timm

NUM_CLASSES = 1000

MODEL_REGISTRY = {
    "vit_s16": "vit_small_patch16_224",
    "vit_b16": "vit_base_patch16_224",
}


def vit_s16_imagenet(drop_path_rate=0.1):
    """Create ViT-S/16 with stochastic depth for DeiT training.

    22M params — direct comparison to ResNet-50 (25.6M).
    90-epoch schedule achieves ~76-77% top-1.
    """
    return timm.create_model(
        "vit_small_patch16_224",
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_path_rate=drop_path_rate,
    )


def vit_b16_imagenet(drop_path_rate=0.1):
    """Create ViT-B/16 with stochastic depth for DeiT training.

    86M params. 300-epoch schedule achieves ~81% top-1.
    """
    return timm.create_model(
        "vit_base_patch16_224",
        pretrained=False,
        num_classes=NUM_CLASSES,
        drop_path_rate=drop_path_rate,
    )


def get_model(name="vit_s16", drop_path_rate=0.1):
    """Create a ViT model by name."""
    if name == "vit_s16":
        return vit_s16_imagenet(drop_path_rate)
    elif name == "vit_b16":
        return vit_b16_imagenet(drop_path_rate)
    else:
        raise ValueError(f"Unknown model: {name}. Choose from: {list(MODEL_REGISTRY)}")


def verify_model():
    """Print model stats for sanity checking across environments."""
    torch.manual_seed(42)
    for name in MODEL_REGISTRY:
        model = get_model(name)
        model.eval()
        param_count = sum(p.numel() for p in model.parameters())
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        print(f"Model: {name} ({MODEL_REGISTRY[name]})")
        print(f"  Parameters: {param_count:,}")
        print(f"  Input:  {tuple(x.shape)} → Output: {tuple(out.shape)}")
        print()


if __name__ == "__main__":
    verify_model()
