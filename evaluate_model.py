"""
evaluate_model.py — YOLOv8 Validation & Metrics Generator
=========================================================
Evaluates a trained YOLOv8 model on the test dataset.
Generates metrics (Precision, Recall, mAP) and saves graphs
like the Confusion Matrix to your results folder for project
documentation.

Usage:
    python evaluate_model.py
    python evaluate_model.py --weights runs/waste_detector/weights/best.pt --data ./dataset/data.yaml
"""

import argparse
from pathlib import Path
import sys

from ultralytics import YOLO


def get_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLOv8 model and generate test metrics."
    )
    parser.add_argument(
        "--weights", "-w", type=str,
        default="runs/waste_detector/weights/best.pt",
        help="Path to your trained weights file (best.pt).",
    )
    parser.add_argument(
        "--data", "-d", type=str,
        default="./dataset/data.yaml",
        help="Path to your data.yaml file.",
    )
    parser.add_argument(
        "--split", type=str, default="test",
        choices=["val", "test"],
        help="Which split to evaluate on. Usually 'test' for final metrics.",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Inference image size (must match training size).",
    )
    parser.add_argument(
        "--project", type=str, default="runs",
        help="Where to save the evaluation results/graphs.",
    )
    parser.add_argument(
        "--name", type=str, default="waste_evaluation",
        help="Folder name for these specific results.",
    )
    return parser.parse_args()


def evaluate(args):
    # ── 1. Validate paths ──────────────────────────────────────────────
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"[ERROR] Weights not found: {weights_path}")
        print("        You need to train a model first: python train_model.py")
        sys.exit(1)

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] Dataset config not found: {data_path}")
        sys.exit(1)

    # ── 2. Load the trained model ──────────────────────────────────────
    print(f"\n🔧 Loading trained model from: {weights_path}")
    model = YOLO(str(weights_path))

    # ── 3. Run validation ──────────────────────────────────────────────
    print(f"\n📊 Evaluating on the '{args.split}' split...")
    
    # model.val() automatically computes mAP, Precision, Recall, and 
    # saves a confusion matrix and precision-recall curves to disk.
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        plots=True,          # Forces generation of graphs and confusion matrix
        save_json=True,      # Save raw metrics to JSON for custom parsing if needed
        conf=0.25,           # Confidence threshold for evaluation
        iou=0.6,             # NMS IoU threshold
    )

    # ── 4. Print Summary for Reports ───────────────────────────────────
    print("\n" + "═" * 50)
    print("🏆  EVALUATION RESULTS (For Documentation)")
    print("═" * 50)
    
    # Depending on whether the model is detection or classification,
    # the metrics object properties differ slightly.
    # We use a try-except to handle detection metrics safely.
    try:
        # For object detection:
        mAP50 = metrics.box.map50
        mAP50_95 = metrics.box.map
        
        print(f"Overall mAP @ 0.50      : {mAP50:.4f}  (Mean Average Precision)")
        print(f"Overall mAP @ 0.50-0.95 : {mAP50_95:.4f}  (Stricter metric)")
        print("\nPer-class mAP50:")
        
        # Print class-wise metrics if available
        for i, class_index in enumerate(metrics.box.ap_class_index):
            class_name = model.names[class_index]
            class_map = metrics.box.maps[i] # map50-95
            print(f"  • {class_name:<10}: {class_map:.4f}")
            
    except AttributeError:
        # Fallback if it's a pure classification model or different format
        print("Note: Detailed box metrics.box not found. Printing top1/top5 instead.")
        if hasattr(metrics, 'top1'):
            print(f"Top-1 Accuracy: {metrics.top1:.4f}")
            print(f"Top-5 Accuracy: {metrics.top5:.4f}")
        else:
            print("Look in the saved directory for the text metrics file.")

    save_dir = Path(args.project) / args.name
    print(f"""
📁  GRAPHS AND PLOTS SAVED TO:  {save_dir}/
    Include these visualisations in your project report:
    
    1. confusion_matrix.png       ← Proves where the model gets confused (e.g., Glass vs Plastic)
    2. F1_curve.png               ← Shows optimal confidence threshold
    3. PR_curve.png               ← Precision vs Recall trade-off
    4. val_batch0_labels.jpg      ← Ground truth (what it actually is)
    5. val_batch0_pred.jpg        ← Predictions (what the model guessed)
""")


if __name__ == "__main__":
    args = get_args()
    evaluate(args)
