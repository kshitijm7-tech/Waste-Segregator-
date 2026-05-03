"""
infer.py — Real-Time Waste Detection via Webcam
=================================================
Opens your laptop's default camera, runs each frame through a trained
YOLOv8 model, and draws bounding boxes with class labels and confidence
scores on the live video feed.

Controls:
    q  — Quit and release the camera
    s  — Save a screenshot of the current frame
    p  — Pause / resume the feed

Usage:
    python infer.py
    python infer.py --weights runs/waste_detector/weights/best.pt
    python infer.py --weights best.pt --camera 1 --conf 0.4
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                    COLOUR PALETTE (per class)                        ║
# ╚══════════════════════════════════════════════════════════════════════╝
# BGR colours — one per waste category for visually distinct bounding boxes.
CLASS_COLOURS = {
    "Plastic":  (0, 165, 255),   # Orange
    "Metal":    (192, 192, 192), # Silver
    "Paper":    (0, 200, 200),   # Yellow-ish
    "Glass":    (255, 200, 0),   # Cyan-blue
    "Organic":  (0, 180, 0),     # Green
}
DEFAULT_COLOUR = (255, 255, 255)  # White fallback


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                         CLI ARGUMENTS                                ║
# ╚══════════════════════════════════════════════════════════════════════╝

def get_args():
    parser = argparse.ArgumentParser(
        description="Real-time waste detection using a trained YOLOv8 model."
    )
    parser.add_argument(
        "--weights", "-w", type=str,
        default="runs/waste_detector/weights/best.pt",
        help="Path to the trained YOLOv8 weights file (best.pt).",
    )
    parser.add_argument(
        "--camera", "-c", type=int, default=0,
        help="Camera index (0 = default laptop webcam, 1 = external, etc.).",
    )
    parser.add_argument(
        "--conf", type=float, default=0.35,
        help=(
            "Minimum confidence threshold (0.0–1.0).  Detections below "
            "this score are hidden.  Lower = more detections but more "
            "false positives.  Default: 0.35."
        ),
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Inference image size.  Must match what you trained with.",
    )
    parser.add_argument(
        "--save-log", action="store_true",
        help="Append every detection to a CSV log file (detections.csv).",
    )
    return parser.parse_args()


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                       DRAWING HELPERS                                ║
# ╚══════════════════════════════════════════════════════════════════════╝

def draw_detections(frame, results, conf_thresh: float):
    """
    Draw bounding boxes, class labels, and confidence scores on *frame*.

    Parameters
    ----------
    frame       : The raw BGR frame from OpenCV.
    results     : Ultralytics Results object from model.predict().
    conf_thresh : Minimum confidence to display a detection.

    Returns
    -------
    frame       : Annotated frame (same object, mutated in place).
    detections  : List of dicts with keys {class, confidence, bbox}.
    """
    detections = []

    for result in results:
        # result.boxes contains all detected bounding boxes for this frame
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            continue

        for box in boxes:
            # ── Extract data ────────────────────────────────────────
            conf = float(box.conf[0])          # Confidence score
            if conf < conf_thresh:
                continue

            cls_id = int(box.cls[0])            # Numeric class index
            cls_name = result.names[cls_id]     # Human-readable label
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding-box corners

            detections.append({
                "class": cls_name,
                "confidence": conf,
                "bbox": (x1, y1, x2, y2),
            })

            # ── Colour ─────────────────────────────────────────────
            colour = CLASS_COLOURS.get(cls_name, DEFAULT_COLOUR)

            # ── Bounding box ───────────────────────────────────────
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness=2)

            # ── Label background (filled rectangle for readability) ─
            label = f"{cls_name}  {conf:.0%}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
            )
            cv2.rectangle(
                frame,
                (x1, y1 - th - 10),
                (x1 + tw + 6, y1),
                colour,
                thickness=-1,  # filled
            )

            # ── Label text ─────────────────────────────────────────
            cv2.putText(
                frame,
                label,
                (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,                   # font scale
                (0, 0, 0),             # black text on coloured background
                thickness=1,
                lineType=cv2.LINE_AA,  # anti-aliased for smoother text
            )

    return frame, detections


def draw_hud(frame, fps: float, det_count: int, paused: bool):
    """Draw a heads-up display with FPS and detection count."""
    h, w = frame.shape[:2]

    # ── Semi-transparent top bar ────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # ── FPS counter (top-left) ──────────────────────────────────────
    cv2.putText(
        frame, f"FPS: {fps:.1f}", (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
    )

    # ── Detection count (top-centre) ────────────────────────────────
    count_text = f"Detections: {det_count}"
    cv2.putText(
        frame, count_text, (w // 2 - 80, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
    )

    # ── Controls hint (top-right) ───────────────────────────────────
    hint = "PAUSED" if paused else "Q=Quit  S=Save  P=Pause"
    cv2.putText(
        frame, hint, (w - 310, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA,
    )

    return frame


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                         CSV LOGGER                                   ║
# ╚══════════════════════════════════════════════════════════════════════╝

def log_detections(detections: list, log_path: Path):
    """Append detection rows to a CSV file."""
    import csv

    file_exists = log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "class", "confidence", "x1", "y1", "x2", "y2"])
        ts = datetime.now().isoformat(timespec="milliseconds")
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            writer.writerow([ts, d["class"], f"{d['confidence']:.4f}", x1, y1, x2, y2])


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                           MAIN LOOP                                  ║
# ╚══════════════════════════════════════════════════════════════════════╝

def main():
    args = get_args()

    # ── Load trained model ──────────────────────────────────────────
    weights = Path(args.weights)
    if not weights.exists():
        print(f"[ERROR] Weights file not found: {weights}")
        print("        Train a model first with:  python train_model.py")
        sys.exit(1)

    print(f"🔧  Loading model from: {weights}")
    model = YOLO(str(weights))

    # ── Open webcam ─────────────────────────────────────────────────
    print(f"📷  Opening camera {args.camera}…")
    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Check your camera index (--camera).")
        sys.exit(1)

    # Try to set a reasonable resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"✅  Camera opened — resolution {int(cap.get(3))}×{int(cap.get(4))}")
    print("    Press 'q' to quit, 's' to save a screenshot, 'p' to pause.\n")

    log_path = Path("detections.csv") if args.save_log else None
    paused = False
    prev_time = time.time()
    screenshot_dir = Path("screenshots")

    # ── Frame loop ──────────────────────────────────────────────────
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame — camera may be disconnected.")
                break

            # ── Run YOLOv8 inference ────────────────────────────────
            # verbose=False suppresses per-frame console spam
            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                verbose=False,
            )

            # ── Draw bounding boxes + labels ────────────────────────
            frame, detections = draw_detections(frame, results, args.conf)

            # ── Log to CSV (if enabled) ─────────────────────────────
            if log_path and detections:
                log_detections(detections, log_path)

        # ── Calculate FPS ───────────────────────────────────────────
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time

        # ── Draw HUD overlay ────────────────────────────────────────
        display = draw_hud(
            frame.copy() if paused else frame,
            fps,
            len(detections) if not paused else 0,
            paused,
        )

        # ── Show the annotated frame ────────────────────────────────
        cv2.imshow("Waste Detector — YOLOv8", display)

        # ── Handle key presses ──────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            # Quit
            print("\n👋  Exiting…")
            break

        elif key == ord("s"):
            # Save screenshot
            screenshot_dir.mkdir(exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = screenshot_dir / f"waste_detect_{ts}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"📸  Screenshot saved: {path}")

        elif key == ord("p"):
            # Toggle pause
            paused = not paused
            print(f"{'⏸  Paused' if paused else '▶  Resumed'}")

    # ── Cleanup ─────────────────────────────────────────────────────
    cap.release()                  # Release the webcam hardware
    cv2.destroyAllWindows()        # Close all OpenCV windows
    print("✅  Camera released. Goodbye!")


if __name__ == "__main__":
    main()
