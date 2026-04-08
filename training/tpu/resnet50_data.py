"""ImageNet-1K data loading via HuggingFace datasets for TPU v6e-8.

Storage constraint: ~80-97GB disk, ImageNet is 167GB. Strategy:
- Training: HF streaming with native file-level sharding (no full download)
- Validation: Downloaded once on rank 0, cached locally (~6.7GB)

Key design for multi-process TPU training (torch_xla.launch spawns 8 procs):
- Training uses HF split_dataset_by_node() for file-level sharding per rank,
  then DataLoader worker sharding. Each worker only downloads its 1/N slice.
- Validation downloaded by rank 0, barrier synced, then loaded by all ranks.
  DistributedSampler splits 50K val images across 8 chips.
"""

import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader, IterableDataset, Dataset
from torch.utils.data.distributed import DistributedSampler

from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 1000
TRAIN_SIZE = 1281167


def normalize(tensor, mean, std):
    """Normalize a float tensor image with mean and std."""
    for t, m, s in zip(tensor, mean, std):
        t.sub_(m).div_(s)
    return tensor


def pil_to_tensor(img):
    """Convert PIL Image to float tensor [0, 1]."""
    img = img.convert("RGB")
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    t = t.view(img.size[1], img.size[0], 3).permute(2, 0, 1).float().div_(255.0)
    return t


def random_resized_crop(img, size=224, scale=(0.08, 1.0), ratio=(3./4., 4./3.)):
    """Random resized crop augmentation."""
    w, h = img.size
    area = h * w

    for _ in range(10):
        target_area = random.uniform(scale[0], scale[1]) * area
        log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        aspect_ratio = math.exp(random.uniform(log_ratio[0], log_ratio[1]))

        nw = int(round(math.sqrt(target_area * aspect_ratio)))
        nh = int(round(math.sqrt(target_area / aspect_ratio)))

        if 0 < nw <= w and 0 < nh <= h:
            i = random.randint(0, h - nh)
            j = random.randint(0, w - nw)
            img = img.crop((j, i, j + nw, i + nh))
            return img.resize((size, size), Image.BILINEAR)

    # Fallback: center crop
    in_ratio = w / h
    if in_ratio < ratio[0]:
        nw = w
        nh = int(round(w / ratio[0]))
    elif in_ratio > ratio[1]:
        nh = h
        nw = int(round(h * ratio[1]))
    else:
        nw, nh = w, h
    i = (h - nh) // 2
    j = (w - nw) // 2
    img = img.crop((j, i, j + nw, i + nh))
    return img.resize((size, size), Image.BILINEAR)


def train_transform(img):
    """Standard ImageNet training augmentation."""
    img = random_resized_crop(img, 224)
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    tensor = pil_to_tensor(img)
    return normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)


def val_transform(img):
    """Standard ImageNet validation transform: resize 256 -> center crop 224."""
    w, h = img.size
    if w < h:
        new_w = 256
        new_h = int(256 * h / w)
    else:
        new_h = 256
        new_w = int(256 * w / h)
    img = img.resize((new_w, new_h), Image.BILINEAR)

    w, h = img.size
    left = (w - 224) // 2
    top = (h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    tensor = pil_to_tensor(img)
    return normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)


class HFStreamingTrainDataset(IterableDataset):
    """Streams ImageNet training data from HuggingFace with proper sharding.

    Uses HF-native split_dataset_by_node() for file-level sharding so each
    rank only downloads its 1/world_size portion of the data. DataLoader
    workers further sub-shard within each rank.

    This avoids the catastrophic pattern where all workers download the
    entire stream and discard most of it.
    """

    def __init__(self, hf_token, shuffle_buffer=5000, world_size=1, rank=0,
                 max_retries=5):
        super().__init__()
        self.hf_token = hf_token
        self.shuffle_buffer = shuffle_buffer
        self.world_size = world_size
        self.rank = rank
        self.max_retries = max_retries

    def _create_stream(self):
        """Create a new HF streaming dataset, sharded for this rank."""
        from datasets import load_dataset
        from datasets.distributed import split_dataset_by_node

        ds = load_dataset(
            "ILSVRC/imagenet-1k",
            split="train",
            streaming=True,
            token=self.hf_token,
        )
        # File-level sharding: each rank gets ~1/world_size of parquet files
        # This is the key optimization -- only downloads our slice
        ds = split_dataset_by_node(ds, rank=self.rank, world_size=self.world_size)
        ds = ds.shuffle(seed=None, buffer_size=self.shuffle_buffer)
        return ds

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        num_workers = worker_info.num_workers if worker_info else 1
        worker_id = worker_info.id if worker_info else 0

        for attempt in range(self.max_retries):
            try:
                ds = self._create_stream()
                for idx, example in enumerate(ds):
                    # Sub-shard across DataLoader workers within this rank
                    if idx % num_workers != worker_id:
                        continue
                    img = example["image"]
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    tensor = train_transform(img)
                    yield tensor, example["label"]
                return  # Successfully completed full epoch
            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait = 2 ** attempt
                    import logging
                    logging.getLogger(__name__).warning(
                        f"HF stream error (retry {attempt+1}/{self.max_retries}): {e}. "
                        f"Retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    raise

    def __len__(self):
        return TRAIN_SIZE // self.world_size


class HFValDataset(Dataset):
    """ImageNet validation set loaded from HuggingFace (cached locally).

    Must be downloaded by rank 0 first, then other ranks can read from cache.
    Uses data_files filter to download only val parquets (~6.7GB), not full dataset.
    """

    def __init__(self, hf_token, cache_dir=None):
        from datasets import load_dataset
        self.ds = load_dataset(
            "parquet",
            data_files={"validation": "hf://datasets/ILSVRC/imagenet-1k/data/validation-*.parquet"},
            split="validation",
            token=hf_token,
            cache_dir=cache_dir,
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        example = self.ds[idx]
        img = example["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        tensor = val_transform(img)
        return tensor, example["label"]


def download_val_dataset(hf_token, cache_dir):
    """Download validation set only (call only from rank 0).

    Uses data_files with hf:// URLs to download only the 14 validation
    parquets (~6.7GB) instead of the full 167GB dataset.
    After processing, cleans up raw blob cache to save disk.
    """
    import shutil
    from datasets import load_dataset
    load_dataset(
        "parquet",
        data_files={"validation": "hf://datasets/ILSVRC/imagenet-1k/data/validation-*.parquet"},
        split="validation",
        token=hf_token,
        cache_dir=cache_dir,
    )
    # Clean up raw parquet blobs -- the processed Arrow data in cache_dir is all we need
    blob_dir = os.path.expanduser("~/.cache/huggingface/hub/datasets--ILSVRC--imagenet-1k")
    if os.path.isdir(blob_dir):
        shutil.rmtree(blob_dir, ignore_errors=True)


def get_streaming_dataloaders(
    batch_size=128,
    num_workers=4,
    hf_token=None,
    cache_dir=None,
    world_size=1,
    rank=0,
    val_dataset=None,
):
    """Create train (streaming) and val (cached) dataloaders.

    Args:
        batch_size: Per-device batch size.
        num_workers: DataLoader workers per rank (8 recommended; host has 180 vCPUs).
        hf_token: HuggingFace API token for gated dataset access.
        cache_dir: Cache directory for validation set.
        world_size: Total number of devices.
        rank: Current device rank.
        val_dataset: Pre-loaded validation dataset (avoids redundant loading).

    Returns:
        (train_loader, val_loader)
    """
    train_dataset = HFStreamingTrainDataset(
        hf_token=hf_token,
        shuffle_buffer=5000,
        world_size=world_size,
        rank=rank,
    )

    if val_dataset is None:
        val_dataset = HFValDataset(hf_token=hf_token, cache_dir=cache_dir)

    # Distribute validation across ranks
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
    ) if world_size > 1 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
        persistent_workers=False,  # Streaming re-creates each epoch anyway
        prefetch_factor=4 if num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    token = os.environ.get("HF_TOKEN", "")
    print("Testing data pipeline...")
    train_ds = HFStreamingTrainDataset(hf_token=token)
    count = 0
    for img, label in train_ds:
        print(f"  Sample {count}: shape={tuple(img.shape)}, label={label}")
        count += 1
        if count >= 3:
            break
    print("Streaming training data works!")
