"""Run YOLO26 inference on a single image with custom-trained weights."""

import argparse
import json
import sys
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO26 inference on a single image with custom weights.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to custom YOLO26 weights (.pt file).",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to the input image.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="Inference image size in pixels (default: 640).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="IoU threshold for NMS when using one-to-many head (default: 0.7).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on, e.g. 'cpu', '0', 'mps' (default: auto).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="runs/predict",
        help="Directory to save annotated results (default: runs/predict).",
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Save detection results as .txt labels.",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Print detection results as JSON to stdout.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the annotated image on screen.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save the annotated image to disk.",
    )
    parser.add_argument(
        "--end2end",
        action="store_true",
        default=True,
        help="Use the NMS-free one-to-one head (default: True).",
    )
    parser.add_argument(
        "--no-end2end",
        dest="end2end",
        action="store_false",
        help="Use the one-to-many head (requires NMS).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    source_path = Path(args.source)

    if not weights_path.exists():
        sys.exit(f"Error: weights file not found: {weights_path}")
    if not source_path.exists():
        sys.exit(f"Error: image file not found: {source_path}")

    print(f"Loading model from {weights_path} ...")
    model = YOLO(str(weights_path))

    predict_kwargs: dict = {
        "imgsz": args.img_size,
        "conf": args.conf,
        "iou": args.iou,
        "save": not args.no_save,
        "save_txt": args.save_txt,
        "project": str(Path(args.save_dir).parent),
        "name": Path(args.save_dir).name,
        "end2end": args.end2end,
    }
    if args.device is not None:
        predict_kwargs["device"] = args.device

    print(f"Running inference on {source_path} ...")
    results = model.predict(source=str(source_path), **predict_kwargs)

    result = results[0]

    detections = []
    for box in result.boxes:
        det = {
            "class_id": int(box.cls.item()),
            "class_name": result.names[int(box.cls.item())],
            "confidence": round(float(box.conf.item()), 4),
            "bbox_xyxy": [round(v, 2) for v in box.xyxy[0].tolist()],
        }
        detections.append(det)

    print(f"\nDetected {len(detections)} object(s):")
    for det in detections:
        print(
            f"  [{det['class_name']}] conf={det['confidence']:.2f}  "
            f"bbox={det['bbox_xyxy']}"
        )

    if args.save_json:
        print("\n--- JSON ---")
        print(json.dumps(detections, indent=2))

    if args.show:
        result.show()

    if not args.no_save:
        save_path = Path(args.save_dir)
        print(f"\nAnnotated image saved to {save_path}/")


if __name__ == "__main__":
    main()
