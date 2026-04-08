"""ImageNet-1K data loading with DeiT augmentation for ViT training.

Training augmentation (stronger than ResNet — critical for ViT from scratch):
- RandomResizedCrop(224, bicubic) + RandomHorizontalFlip
- RandAugment(num_ops=2, magnitude=9)
- ColorJitter(0.3)
- Normalize + RandomErasing(p=0.25)

Mixup/CutMix are applied at the batch level in the training loop (not here),
because they blend pairs of samples and modify labels to soft targets.

Validation: Resize(256) + CenterCrop(224) + Normalize (same as ResNet)

Dataset layout expected (standard ImageFolder):
    <data_dir>/train/<class_id>/*.JPEG
    <data_dir>/val/<class_id>/*.JPEG
"""

import os

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torchvision.datasets as datasets
import torchvision.transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 1000


def get_train_transform():
    return T.Compose([
        T.RandomResizedCrop(224, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandAugment(num_ops=2, magnitude=9),
        T.ColorJitter(0.3, 0.3, 0.3),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        T.RandomErasing(p=0.25),
    ])


def get_val_transform():
    return T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_datasets(data_dir="/home/alpha/pytorch-for-asics-train/imagenet"):
    """Load ImageNet train and val datasets."""
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"ImageNet train directory not found: {train_dir}\n"
            f"Run imagenet_resnet/download_imagenet.py first."
        )
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(
            f"ImageNet val directory not found: {val_dir}\n"
            f"Run imagenet_resnet/download_imagenet.py first."
        )

    train_dataset = datasets.ImageFolder(train_dir, transform=get_train_transform())
    val_dataset = datasets.ImageFolder(val_dir, transform=get_val_transform())

    return train_dataset, val_dataset


def get_dataloaders(
    batch_size=256,
    num_workers=8,
    data_dir="/home/alpha/pytorch-for-asics-train/imagenet",
    distributed=False,
    rank=0,
    world_size=1,
):
    """Create train and val dataloaders with optional DDP support.

    Returns:
        (train_loader, val_loader, train_sampler)
        train_sampler is returned so the caller can call set_epoch() each epoch.
        When not distributed, train_sampler is None.
    """
    train_dataset, val_dataset = get_datasets(data_dir)

    if distributed:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True,
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=rank, shuffle=False,
        )
        train_shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        train_shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    return train_loader, val_loader, train_sampler


def verify_data(data_dir="/home/alpha/pytorch-for-asics-train/imagenet"):
    """Print dataset stats for verification."""
    train_dataset, val_dataset = get_datasets(data_dir)
    print(f"Train images: {len(train_dataset):,}")
    print(f"Val images:   {len(val_dataset):,}")
    print(f"Classes:      {len(train_dataset.classes)}")
    print(f"First 5 classes: {train_dataset.classes[:5]}")


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/alpha/pytorch-for-asics-train/imagenet"
    verify_data(data_dir)
