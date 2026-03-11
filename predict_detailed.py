"""
Detailed YOLO26 inference script with full result extraction.

Loads custom weights, runs on a single image, and demonstrates how to extract
bounding boxes, class labels, confidences, and optionally segmentation masks
or keypoints depending on the model variant.
"""

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def load_model(weights: str, device: str | None = None) -> YOLO:
    """Load a YOLO26 model from a custom weights file."""
    model = YOLO(weights)
    if device:
        model.to(device)
    return model


def predict_image(
    model: YOLO,
    image_path: str,
    *,
    conf: float = 0.25,
    iou: float = 0.7,
    imgsz: int = 640,
) -> dict:
    """
    Run inference on a single image and return structured results.

    Returns a dict with keys:
        - image_path: str
        - image_shape: (H, W, C)
        - detections: list of dicts with class_id, class_name, confidence, bbox
        - annotated_image: numpy array (BGR) with drawn boxes
    """
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        save=False,
        verbose=False,
    )
    result = results[0]

    detections = []
    for box in result.boxes:
        detections.append({
            "class_id": int(box.cls.item()),
            "class_name": result.names[int(box.cls.item())],
            "confidence": round(float(box.conf.item()), 4),
            "bbox_xyxy": [round(v, 2) for v in box.xyxy[0].tolist()],
            "bbox_xywh": [round(v, 2) for v in box.xywh[0].tolist()],
        })

    return {
        "image_path": str(image_path),
        "image_shape": result.orig_shape,
        "detections": detections,
        "annotated_image": result.plot(),
    }


def save_annotated(image: np.ndarray, output_path: str) -> None:
    """Save an annotated BGR image to disk."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, image)
    print(f"Saved annotated image to {output_path}")


def print_summary(result: dict) -> None:
    """Print a human-readable summary of detection results."""
    dets = result["detections"]
    h, w = result["image_shape"][:2]
    print(f"Image: {result['image_path']}  ({w}x{h})")
    print(f"Detections: {len(dets)}")
    for i, d in enumerate(dets):
        print(
            f"  {i+1}. {d['class_name']:>15s}  "
            f"conf={d['confidence']:.3f}  "
            f"xyxy={d['bbox_xyxy']}"
        )


if __name__ == "__main__":
    # ---- Configuration ---- #
    WEIGHTS = "path/to/your/best.pt"       # <-- replace with your weights
    IMAGE = "path/to/your/image.jpg"       # <-- replace with your image
    OUTPUT = "runs/predict/result.jpg"
    CONF_THRESHOLD = 0.25
    IMG_SIZE = 640
    # ----------------------- #

    model = load_model(WEIGHTS)
    result = predict_image(
        model,
        IMAGE,
        conf=CONF_THRESHOLD,
        imgsz=IMG_SIZE,
    )
    print_summary(result)
    save_annotated(result["annotated_image"], OUTPUT)
