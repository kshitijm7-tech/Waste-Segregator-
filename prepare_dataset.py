"""
prepare_dataset.py — Dataset Organizer for YOLOv8 Classification
=================================================================
Takes a source folder of waste images (with class subfolders like Plastic/,
Metal/, Paper/, Glass/, Organic/) and splits them into train/val/test sets,
then generates the required data.yaml for YOLOv8 classify training.

Usage:
    python prepare_dataset.py --source ./raw_data --output ./dataset --seed 42
"""

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    print("[ERROR] PyYAML is not installed. Run:  pip install pyyaml")
    sys.exit(1)


# ── Supported image extensions ──────────────────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

# ── Default split ratios ────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.20
TEST_RATIO  = 0.10


def collect_images(class_dir: Path) -> list[Path]:
    """Return a sorted list of image file paths inside *class_dir*."""
    return sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_list(items: list, train_r: float, val_r: float, seed: int):
    """Shuffle *items* in-place and return (train, val, test) sublists."""
    random.seed(seed)
    random.shuffle(items)

    n = len(items)
    train_end = int(n * train_r)
    val_end   = train_end + int(n * val_r)

    return items[:train_end], items[train_end:val_end], items[val_end:]


def copy_files(file_list: list[Path], dest_dir: Path):
    """Copy every file in *file_list* into *dest_dir*, creating it if needed."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for f in file_list:
        shutil.copy2(f, dest_dir / f.name)


def generate_data_yaml(output_dir: Path, class_names: list[str]):
    """Write a YOLOv8-compatible data.yaml inside *output_dir*."""
    data = {
        "path": str(output_dir.resolve()),
        "train": "train",
        "val": "val",
        "test": "test",
        "nc": len(class_names),
        "names": class_names,
    }
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh, default_flow_style=False, sort_keys=False)
    return yaml_path


def print_summary(stats: dict, class_names: list[str]):
    """Pretty-print a table of per-class split counts."""
    header = f"{'Class':<15} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>7}"
    sep = "─" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)

    totals = {"train": 0, "val": 0, "test": 0, "total": 0}
    for cls in class_names:
        s = stats[cls]
        print(f"{cls:<15} {s['train']:>7} {s['val']:>7} {s['test']:>7} {s['total']:>7}")
        for k in totals:
            totals[k] += s[k]

    print(sep)
    print(f"{'TOTAL':<15} {totals['train']:>7} {totals['val']:>7} {totals['test']:>7} {totals['total']:>7}")
    print(sep)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a waste-image dataset for YOLOv8 classification training."
    )
    parser.add_argument(
        "--source", "-s",
        type=str, required=True,
        help="Path to the source directory containing class subfolders (e.g., Plastic/, Metal/, …).",
    )
    parser.add_argument(
        "--output", "-o",
        type=str, default="./dataset",
        help="Path where the organised dataset will be created (default: ./dataset).",
    )
    parser.add_argument(
        "--seed",
        type=int, default=42,
        help="Random seed for reproducible splits (default: 42).",
    )
    args = parser.parse_args()

    source_dir = Path(args.source).resolve()
    output_dir = Path(args.output).resolve()

    # ── Validate source ─────────────────────────────────────────────────
    if not source_dir.is_dir():
        print(f"[ERROR] Source directory does not exist: {source_dir}")
        sys.exit(1)

    # Discover class subfolders (skip hidden dirs)
    class_dirs = sorted(
        d for d in source_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    if not class_dirs:
        print(f"[ERROR] No class subfolders found in: {source_dir}")
        sys.exit(1)

    class_names = [d.name for d in class_dirs]
    print(f"[INFO] Found {len(class_names)} classes: {class_names}")

    # ── Prepare output directory ────────────────────────────────────────
    if output_dir.exists():
        print(f"[WARN] Output directory already exists — files may be overwritten: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Split & copy per class ──────────────────────────────────────────
    stats: dict[str, dict[str, int]] = {}

    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        images = collect_images(cls_dir)

        if not images:
            print(f"[WARN] No images found in {cls_dir}, skipping.")
            stats[cls_name] = {"train": 0, "val": 0, "test": 0, "total": 0}
            continue

        train_imgs, val_imgs, test_imgs = split_list(
            images, TRAIN_RATIO, VAL_RATIO, seed=args.seed
        )

        copy_files(train_imgs, output_dir / "train" / cls_name)
        copy_files(val_imgs,   output_dir / "val"   / cls_name)
        copy_files(test_imgs,  output_dir / "test"  / cls_name)

        stats[cls_name] = {
            "train": len(train_imgs),
            "val":   len(val_imgs),
            "test":  len(test_imgs),
            "total": len(images),
        }

    # ── Generate data.yaml ──────────────────────────────────────────────
    yaml_path = generate_data_yaml(output_dir, class_names)
    print(f"\n[INFO] data.yaml written to: {yaml_path}")

    # ── Summary ─────────────────────────────────────────────────────────
    print_summary(stats, class_names)
    print(f"\n✅  Dataset ready at: {output_dir}")
    print("    Next step → train with:  yolo classify train model=yolov8n-cls.pt data=<path>/data.yaml epochs=50 imgsz=224")


if __name__ == "__main__":
    main()
