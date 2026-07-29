import base64
import io
import logging
from pathlib import Path

import cv2
import numpy as np
import requests
from django.conf import settings
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

_model = None

MAX_IMAGE_SIDE = 1600
PREVIEW_MAX_SIDE = 480
PREVIEW_JPEG_QUALITY = 60
CONFIDENCE_MIN = 0.5
INFERENCE_IMGSZ = 320
URL_TIMEOUT = 15
URL_MAX_BYTES = 10 * 1024 * 1024

LABEL_FONT_SIZE = 14
LABEL_GAP = 16
LABEL_EST_WIDTH = 100

LABEL_STYLES = {
    "cat": {"stroke": "#e67e22", "fill": "rgba(230, 126, 34, 0.18)"},
    "dog": {"stroke": "#2980b9", "fill": "rgba(41, 128, 185, 0.18)"},
}
DEFAULT_STYLE = {"stroke": "#8e44ad", "fill": "rgba(142, 68, 173, 0.18)"}


def _weights_path():
    return Path(settings.BASE_DIR) / "animal_detection" / "weights" / "best.pt"


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO

        weights = _weights_path()
        if not weights.exists():
            raise FileNotFoundError(
                f"Model weights not found at {weights}. "
                "Place your trained best.pt file there."
            )
        _model = YOLO(str(weights))
    return _model


def _load_image_from_file(image_file):
    img = Image.open(image_file)
    img.draft("RGB", (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    return img


def load_image_from_url(url):
    """Fetch an image from a URL with size and content-type checks."""
    headers = {"User-Agent": "models_in_one/1.0"}
    with requests.get(url, timeout=URL_TIMEOUT, stream=True, headers=headers) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type and not content_type.startswith("image/"):
            raise ValueError("URL must point to an image (image/* content type).")

        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            total += len(chunk)
            if total > URL_MAX_BYTES:
                raise ValueError("Image from URL must be 10 MB or smaller.")
            chunks.append(chunk)

    buffer = io.BytesIO(b"".join(chunks))
    return _load_image_from_file(buffer)


def _preview_data_url(img):
    preview = img.copy()
    preview.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=PREVIEW_JPEG_QUALITY, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}", preview.size


def _preview_scale(img, preview_size):
    pw, ph = preview_size
    iw, ih = img.size
    if iw == 0 or ih == 0:
        return 1.0, 1.0
    return pw / iw, ph / ih


def _polygon_to_path(points, scale_x, scale_y):
    """Convert polygon points to an SVG path in preview coordinates."""
    if len(points) < 3:
        return None

    contour = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    peri = cv2.arcLength(contour, True)
    epsilon = max(1.0, 0.002 * peri)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    scaled = []
    for pt in approx:
        x, y = pt[0]
        scaled.append((int(round(x * scale_x)), int(round(y * scale_y))))

    if len(scaled) < 3:
        return None

    parts = [f"M {scaled[0][0]} {scaled[0][1]}"]
    parts.extend(f"L {x} {y}" for x, y in scaled[1:])
    parts.append("Z")
    return " ".join(parts)


def _label_anchor(points, scale_x, scale_y, preview_w, preview_h):
    """Place label outside the outline so it does not cover the animal."""
    xs = [p[0] * scale_x for p in points]
    ys = [p[1] * scale_y for p in points]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    gap = LABEL_GAP
    text_h = LABEL_FONT_SIZE

    # Prefer right side (usually clear on street/portrait photos)
    if x2 + gap + LABEL_EST_WIDTH <= preview_w:
        return int(x2 + gap), int(y1 + text_h), "auto"

    # Above: anchor bottom edge of text to y1 - gap
    if y1 - gap >= text_h:
        return int(max(0, x1)), int(y1 - gap), "text-after-edge"

    # Below animal
    if y2 + gap + text_h <= preview_h:
        return int(max(0, x1)), int(y2 + gap + text_h), "auto"

    # Left side
    if x1 - gap - LABEL_EST_WIDTH >= 0:
        return int(x1 - gap - LABEL_EST_WIDTH), int(y1 + text_h), "auto"

    # Fallback: top-left corner of preview
    return 4, text_h + 4, "auto"


def _bbox_from_points(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def _boxes_should_merge(box_a, box_b):
    """Merge mask fragments (e.g. body + tail) into one animal."""
    iou = _box_iou(box_a, box_b)
    if iou >= 0.05:
        return True
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    aw, ah = max(ax2 - ax1, 1), max(ay2 - ay1, 1)
    bw, bh = max(bx2 - bx1, 1), max(by2 - by1, 1)
    cx_a, cy_a = _box_center(box_a)
    cx_b, cy_b = _box_center(box_b)
    dist = ((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2) ** 0.5
    threshold = 0.6 * max(aw, ah, bw, bh)
    return dist <= threshold


def _polygon_area(points):
    if len(points) < 3:
        return 0.0
    contour = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    return float(abs(cv2.contourArea(contour)))


def _merge_group(group):
    """Combine nearby fragments; pick label by confidence × mask area."""
    label_scores = {}
    all_points = []
    max_conf = 0.0
    for item in group:
        all_points.extend(item["points"])
        area = _polygon_area(item["points"])
        label_scores[item["label"]] = label_scores.get(item["label"], 0.0) + (
            item["confidence"] * max(area, 1.0)
        )
        max_conf = max(max_conf, item["confidence"])

    hull = cv2.convexHull(np.array(all_points, dtype=np.float32))
    merged_points = [(float(p[0][0]), float(p[0][1])) for p in hull]
    best_label = max(label_scores, key=label_scores.get)
    return {
        "label": best_label,
        "confidence": round(max_conf, 1),
        "points": merged_points,
    }


def merge_fragment_detections(raw_detections):
    """Group overlapping/nearby mask fragments into single animals."""
    if len(raw_detections) <= 1:
        return raw_detections

    boxes = [_bbox_from_points(item["points"]) for item in raw_detections]
    parent = list(range(len(raw_detections)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for i in range(len(raw_detections)):
        for j in range(i + 1, len(raw_detections)):
            if _boxes_should_merge(boxes[i], boxes[j]):
                union(i, j)

    groups = {}
    for index, item in enumerate(raw_detections):
        groups.setdefault(find(index), []).append(item)

    return [_merge_group(group) for group in groups.values()]


def detect_animals(image_source):
    """
    Run segmentation on a PIL Image or file-like upload.
    Returns JSON-serializable detection results for the template.
    """
    if isinstance(image_source, Image.Image):
        img = image_source
    else:
        img = _load_image_from_file(image_source)

    preview_data_url, preview_size = _preview_data_url(img)
    scale_x, scale_y = _preview_scale(img, preview_size)
    pw, ph = preview_size

    rgb = np.array(img)
    model = _get_model()
    results = model.predict(
        source=rgb,
        conf=CONFIDENCE_MIN,
        imgsz=INFERENCE_IMGSZ,
        verbose=False,
    )

    raw_detections = []
    for result in results:
        if result.masks is None or result.boxes is None:
            continue
        names = result.names
        segments = result.masks.xy
        for idx, segment in enumerate(segments):
            if segment is None or len(segment) < 3:
                continue
            class_id = int(result.boxes.cls[idx])
            label = names[class_id]
            confidence = round(float(result.boxes.conf[idx]) * 100, 1)
            points = [(float(p[0]), float(p[1])) for p in segment]
            raw_detections.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "points": points,
                }
            )

    merged = merge_fragment_detections(raw_detections)
    detections = []
    for item in merged:
        path_d = _polygon_to_path(item["points"], scale_x, scale_y)
        if not path_d:
            continue
        label_x, label_y, label_baseline = _label_anchor(
            item["points"], scale_x, scale_y, pw, ph
        )
        style = LABEL_STYLES.get(item["label"], DEFAULT_STYLE)
        detections.append(
            {
                "label": item["label"],
                "confidence": item["confidence"],
                "path_d": path_d,
                "label_x": label_x,
                "label_y": label_y,
                "label_baseline": label_baseline,
                "stroke": style["stroke"],
                "fill": style["fill"],
            }
        )

    return {
        "image": {
            "width": pw,
            "height": ph,
            "original_width": img.size[0],
            "original_height": img.size[1],
        },
        "detections": detections,
        "count": len(detections),
        "preview_data_url": preview_data_url,
    }
