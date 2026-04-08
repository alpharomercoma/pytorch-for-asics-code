"""Download ImageNet-1K from HuggingFace and organize into ImageFolder layout.

Each parquet is processed independently: download → extract raw JPEG bytes →
delete parquet. Workers run in parallel (default 32), keeping at most ~16GB of
temp parquet files on disk at any time. Final images are ~140GB.

Requires access to the gated dataset: https://huggingface.co/datasets/ILSVRC/imagenet-1k
Accept the license on the HuggingFace page before running.

Usage:
    python download_imagenet.py --token hf_... --data-dir /workspace/imagenet
    python download_imagenet.py --verify-only --data-dir /workspace/imagenet
"""

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, login


EXPECTED_COUNTS = {"train": 1281167, "validation": 50000}
_SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARQUET_TMP_DIR = os.path.join(_SCRIPT_DIR, ".parquet_tmp")


def parse_args():
    parser = argparse.ArgumentParser(description="Download ImageNet-1K to ImageFolder layout")
    parser.add_argument("--data-dir", type=str, default=os.path.join(_SCRIPT_DIR, "imagenet"),
                        help="Root directory for ImageNet data")
    parser.add_argument("--token", type=str, default=None,
                        help="HuggingFace token (or set HF_TOKEN env var)")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only verify existing download, don't download")
    parser.add_argument("--workers", type=int, default=32,
                        help="Parallel workers for download+extract")
    return parser.parse_args()


def verify_dataset(data_dir):
    """Check ImageFolder structure and count images."""
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    for split_name, split_dir in [("train", train_dir), ("val", val_dir)]:
        if not os.path.isdir(split_dir):
            print(f"[MISSING] {split_name} directory: {split_dir}")
            continue
        classes = sorted(d for d in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, d)))
        total = sum(len(os.listdir(os.path.join(split_dir, c))) for c in classes)
        print(f"[OK] {split_name}: {len(classes)} classes, {total:,} images")

    classes_file = os.path.join(data_dir, "imagenet_classes.json")
    if os.path.isfile(classes_file):
        with open(classes_file) as f:
            mapping = json.load(f)
        print(f"[OK] Class mapping: {len(mapping)} entries")
    else:
        print(f"[MISSING] Class mapping: {classes_file}")


def process_one_parquet(pq_name, pq_idx, split_dir, label_names):
    """Download one parquet, extract images, delete parquet. Fully independent."""
    # Download to temp dir
    local_path = hf_hub_download(
        "ILSVRC/imagenet-1k",
        pq_name,
        repo_type="dataset",
        local_dir=PARQUET_TMP_DIR,
    )

    # Read and extract
    table = pq.read_table(local_path, columns=["image", "label"])
    images = table.column("image")
    labels = table.column("label")

    saved = 0
    skipped = 0

    for row_idx in range(table.num_rows):
        img_struct = images[row_idx].as_py()
        label_idx = labels[row_idx].as_py()
        class_name = label_names[label_idx]
        raw_bytes = img_struct["bytes"]

        # Naming: {parquet_idx}_{row_idx}.JPEG — no cross-worker coordination needed
        img_path = os.path.join(split_dir, class_name, f"{pq_idx:05d}_{row_idx:05d}.JPEG")

        if os.path.exists(img_path):
            skipped += 1
        else:
            with open(img_path, "wb") as f:
                f.write(raw_bytes)
            saved += 1

    # Delete parquet to free space
    try:
        os.remove(local_path)
    except OSError:
        pass

    return os.path.basename(pq_name), saved, skipped, table.num_rows


def get_label_names():
    """Get class names from dataset metadata via a streaming probe."""
    from datasets import load_dataset
    ds = load_dataset("ILSVRC/imagenet-1k", split="train", streaming=True)
    label_feature = ds.features["label"]
    label_names = label_feature.names
    return label_names, label_feature


def download_and_organize(data_dir, token, workers):
    """Download ImageNet-1K with parallel download+extract pipeline."""
    if token:
        login(token=token)
    elif os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"])
    else:
        print("ERROR: Provide --token or set HF_TOKEN env var.")
        print("You also need to accept the license at:")
        print("  https://huggingface.co/datasets/ILSVRC/imagenet-1k")
        sys.exit(1)

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(PARQUET_TMP_DIR, exist_ok=True)

    # Get label names
    print("Loading dataset metadata...")
    label_names, label_feature = get_label_names()
    print(f"Found {len(label_names)} classes")

    # Save class mapping
    classes_file = os.path.join(data_dir, "imagenet_classes.json")
    if not os.path.exists(classes_file):
        mapping = {}
        for i, name in enumerate(label_names):
            readable = label_feature.int2str(i)
            mapping[name] = {"index": i, "name": readable}
        with open(classes_file, "w") as f:
            json.dump(mapping, f, indent=2)
        print(f"[SAVED] Class mapping → {classes_file}")

    # List parquet files
    api = HfApi()
    repo_files = list(api.list_repo_tree(
        "ILSVRC/imagenet-1k", repo_type="dataset", path_in_repo="data"
    ))

    for split in ["train", "validation"]:
        out_name = "val" if split == "validation" else split
        split_dir = os.path.join(data_dir, out_name)
        expected = EXPECTED_COUNTS[split]

        # Check if already complete
        if os.path.isdir(split_dir):
            n_classes = len([d for d in os.listdir(split_dir)
                            if os.path.isdir(os.path.join(split_dir, d))])
            if n_classes == 1000:
                n_images = sum(
                    len(os.listdir(os.path.join(split_dir, d)))
                    for d in os.listdir(split_dir)
                    if os.path.isdir(os.path.join(split_dir, d))
                )
                if n_images >= expected:
                    print(f"[SKIP] {out_name}/: {n_classes} classes, {n_images:,} images")
                    continue
                print(f"[RESUME] {out_name}/: {n_images:,}/{expected:,}, continuing...")

        # Create all class directories
        for name in label_names:
            os.makedirs(os.path.join(split_dir, name), exist_ok=True)

        # Find parquet files for this split
        parquet_names = sorted([
            f.rfilename for f in repo_files
            if hasattr(f, "rfilename") and f.rfilename.startswith(f"data/{split}-")
        ])
        print(f"\n{out_name}: {len(parquet_names)} parquets, {workers} workers")

        total_saved = 0
        total_skipped = 0
        total_rows = 0
        t0 = time.time()

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_one_parquet, pq_name, pq_idx, split_dir, label_names
                ): pq_name
                for pq_idx, pq_name in enumerate(parquet_names)
            }

            completed = 0
            for future in as_completed(futures):
                basename, saved, skipped, rows = future.result()
                total_saved += saved
                total_skipped += skipped
                total_rows += rows
                completed += 1

                elapsed = time.time() - t0
                processed = total_saved + total_skipped
                rate = processed / elapsed if elapsed > 0 else 0
                remaining = expected - processed
                eta = remaining / rate if rate > 0 else 0
                print(f"  [{completed}/{len(parquet_names)}] {basename}: "
                      f"+{saved}, {skipped} skip "
                      f"(total: {processed:,}/{expected:,}, "
                      f"{rate:.0f} img/s, ETA {eta/60:.0f}m)")

        total_time = time.time() - t0
        print(f"[DONE] {out_name}: {total_saved:,} saved, {total_skipped:,} skipped "
              f"in {total_time/60:.1f}m")

    # Cleanup temp dir
    shutil.rmtree(PARQUET_TMP_DIR, ignore_errors=True)


def main():
    args = parse_args()

    if args.verify_only:
        verify_dataset(args.data_dir)
        return

    download_and_organize(args.data_dir, args.token, args.workers)

    print("\nVerification:")
    verify_dataset(args.data_dir)
    print(f"\nImageNet-1K ready at: {args.data_dir}")


if __name__ == "__main__":
    main()
