"""Evaluate trained ViT on ImageNet-1K validation set.

Loads the best checkpoint and reports:
- Top-1 and Top-5 accuracy
- Per-class accuracy (saved to CSV)
- Val loss

Usage:
    python evaluate.py --checkpoint ./output_pytorch/best_model.pt
    python evaluate.py --checkpoint ./output_pytorch/best_model.pt --model vit_b16
"""

import argparse
import csv
import json
import os

import torch
import torch.nn as nn

from data import get_dataloaders, NUM_CLASSES
from model import get_model, MODEL_REGISTRY


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ViT on ImageNet-1K val set")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--model", type=str, default="vit_s16",
                        choices=list(MODEL_REGISTRY),
                        help="Model variant (default: vit_s16)")
    parser.add_argument("--data-dir", type=str, default="/workspace/imagenet")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, criterion, device, class_names):
    model.eval()
    running_loss = 0.0
    correct = 0
    correct_top5 = 0
    total = 0

    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        _, pred_top5 = outputs.topk(5, 1, True, True)
        correct_top5 += pred_top5.eq(targets.view(-1, 1).expand_as(pred_top5)).sum().item()

        for t, p in zip(targets, predicted):
            class_total[t.item()] += 1
            if t == p:
                class_correct[t.item()] += 1

    test_loss = running_loss / len(loader)
    top1_acc = 100.0 * correct / total
    top5_acc = 100.0 * correct_top5 / total
    per_class_acc = {
        class_names[i]: round(100.0 * class_correct[i] / max(class_total[i], 1), 2)
        for i in range(NUM_CLASSES)
    }

    return test_loss, top1_acc, top5_acc, per_class_acc


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_epoch = checkpoint.get("epoch", "?")
    ckpt_val_acc = checkpoint.get("best_val_acc", "?")

    # Build model and load weights
    model = get_model(args.model).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Get val loader
    _, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers, data_dir=args.data_dir,
    )

    # Get class names from the dataset
    val_dataset = val_loader.dataset
    class_names = val_dataset.classes

    # Load human-readable names if available
    classes_file = os.path.join(args.data_dir, "imagenet_classes.json")
    synset_to_name = {}
    if os.path.isfile(classes_file):
        with open(classes_file) as f:
            raw = json.load(f)
        synset_to_name = {k: v["name"] for k, v in raw.items() if isinstance(v, dict)}

    criterion = nn.CrossEntropyLoss()
    test_loss, top1_acc, top5_acc, per_class_acc = evaluate(
        model, val_loader, criterion, device, class_names
    )

    # Print results
    print()
    print("=" * 50)
    print("  ImageNet-1K Validation Set Evaluation")
    print("=" * 50)
    print(f"  Model:      {args.model} (DeiT)")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"              (epoch {ckpt_epoch}, val_acc={ckpt_val_acc}%)")
    print("-" * 50)
    print(f"  Val Loss:       {test_loss:.4f}")
    print(f"  Top-1 Accuracy: {top1_acc:.2f}%")
    print(f"  Top-5 Accuracy: {top5_acc:.2f}%")
    print("-" * 50)

    # Save per-class accuracy to CSV
    output_dir = os.path.dirname(args.checkpoint)
    csv_path = os.path.join(output_dir, "per_class_accuracy.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "accuracy"])
        for cls_id, acc in sorted(per_class_acc.items(), key=lambda x: x[1], reverse=True):
            readable = synset_to_name.get(cls_id, cls_id)
            writer.writerow([cls_id, readable, acc])
    print(f"  Per-class accuracy saved to: {csv_path}")
    print("=" * 50)

    # Show top 5 and bottom 5 classes
    sorted_classes = sorted(per_class_acc.items(), key=lambda x: x[1], reverse=True)
    print("\n  Top 5 classes:")
    for cls_id, acc in sorted_classes[:5]:
        name = synset_to_name.get(cls_id, cls_id)
        print(f"    {name:30s} ({cls_id}) {acc:.1f}%")
    print("\n  Bottom 5 classes:")
    for cls_id, acc in sorted_classes[-5:]:
        name = synset_to_name.get(cls_id, cls_id)
        print(f"    {name:30s} ({cls_id}) {acc:.1f}%")
    print()


if __name__ == "__main__":
    main()
