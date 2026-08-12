"""YOLO COCO object detection for theft detection frames.

Hand landmarks come from the browser (MediaPipe Hands) to avoid a
server-side mediapipe ↔ protobuf conflict with PaddleOCR.
"""

import base64
import io
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from django.conf import settings
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

_model = None

CONFIDENCE_MIN = 0.45
INFERENCE_IMGSZ = 640
# None = alert on any non-person class; set to a set of labels later for a watchlist
ALERT_CLASSES: Optional[set] = None
EXCLUDED_CLASSES = frozenset({"person"})
BBOX_PAD_FRAC = 0.04
MIN_LANDMARKS_INSIDE = 4
MAX_HAND_TO_OBJ_SIZE_RATIO = 1.85
# COCO often confuses phones with these when the phone is held / partially covered
PHONE_CONFUSION_LABELS = frozenset(
    {
        "laptop",
        "remote",
        "book",
        "mouse",
        "keyboard",
        "tv",
        "bed",
        "dog",
        "cat",
        "suitcase",
        "handbag",
        "backpack",
        "toaster",
        "microwave",
        "oven",
        "sink",
        "refrigerator",
        "couch",
        "dining table",
        "toilet",
        "chair",
        "bench",
        "teddy bear",
        "clock",
        "vase",
        "hair drier",
        "toothbrush",
    }
)
# These are almost never correct as a small handheld box
LARGE_SCENE_LABELS = frozenset(
    {
        "bed",
        "couch",
        "dining table",
        "toilet",
        "refrigerator",
        "oven",
        "tv",
        "bench",
        "chair",
        "dog",
        "cat",
    }
)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def _weights_path():
    return Path(settings.BASE_DIR) / "theft_detection" / "weights" / "yolo11n.pt"


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO

        weights = _weights_path()
        weights.parent.mkdir(parents=True, exist_ok=True)
        # Pretrained COCO nano — Ultralytics downloads on first use if missing
        _model = YOLO(str(weights) if weights.exists() else "yolo11n.pt")
        if not weights.exists():
            try:
                # Persist downloaded weights under the app folder
                src = Path("yolo11n.pt")
                if src.exists():
                    src.replace(weights)
                    _model = YOLO(str(weights))
            except OSError:
                logger.warning("Could not move yolo11n.pt into theft_detection/weights/")
    return _model


def _point_in_padded_box(nx, ny, box, pad_frac=BBOX_PAD_FRAC):
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    px = bw * pad_frac
    py = bh * pad_frac
    return (x1 - px) <= nx <= (x2 + px) and (y1 - py) <= ny <= (y2 + py)


def _hand_span_and_bbox(landmarks):
    xs = [p[0] for p in landmarks]
    ys = [p[1] for p in landmarks]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    return span, [min(xs), min(ys), max(xs), max(ys)]


def _palm_from_landmarks(landmarks):
    idxs = (0, 5, 9, 13, 17)
    pts = [landmarks[i] for i in idxs if i < len(landmarks)]
    if not pts:
        return None
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def _iou_box(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _hand_touches_box(landmarks, box):
    """
    True only for a plausible real grab: several landmarks + palm on the box,
    and hand size not much larger than the object (rejects foreground mime of
    background items).
    """
    if len(landmarks) < 8:
        return False

    span, hand_bb = _hand_span_and_bbox(landmarks)
    obj_size = max(box[2] - box[0], box[3] - box[1])
    if span > 0.02 and obj_size > 0.02 and span > obj_size * MAX_HAND_TO_OBJ_SIZE_RATIO:
        return False

    inside = sum(
        1 for x, y in landmarks if _point_in_padded_box(x, y, box, pad_frac=0.03)
    )
    if inside < MIN_LANDMARKS_INSIDE:
        return False

    palm = _palm_from_landmarks(landmarks)
    if palm is None or not _point_in_padded_box(palm[0], palm[1], box, pad_frac=0.1):
        return False

    # Hand and object must share some region in the frame
    if _iou_box(hand_bb, box) < 0.04 and inside < 8:
        return False

    return True


def _is_stealable(label):
    if label in EXCLUDED_CLASSES:
        return False
    if ALERT_CLASSES is None:
        return True
    return label in ALERT_CLASSES


def _box_geometry(nbox):
    x1, y1, x2, y2 = nbox
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    area = bw * bh
    long_side = max(bw, bh)
    short_side = max(1e-6, min(bw, bh))
    aspect = long_side / short_side
    return area, long_side, short_side, aspect


def _is_phone_sized(area, long_side, short_side, aspect):
    """Typical phone held in-frame: modest area, elongated rectangle."""
    return (
        area < 0.18
        and long_side < 0.55
        and short_side < 0.38
        and 1.15 <= aspect <= 4.0
    )


def _refine_label(label, nbox):
    """
    Fix common COCO mix-ups for handheld phones.
    Returns refined label, or None to drop an impossible detection.
    """
    area, long_side, short_side, aspect = _box_geometry(nbox)
    phone_sized = _is_phone_sized(area, long_side, short_side, aspect)

    # Tiny "furniture / animal" boxes are almost always wrong → phone or drop
    if label in LARGE_SCENE_LABELS and area < 0.22:
        if phone_sized:
            return "cell phone"
        return None

    if phone_sized and label in PHONE_CONFUSION_LABELS:
        return "cell phone"

    # Extra laptop rules (wider / flatter phone-like boxes)
    if label == "laptop" and (area < 0.16 or long_side < 0.42):
        return "cell phone"
    if label == "laptop" and aspect >= 1.7 and area < 0.22:
        return "cell phone"

    return label


def _prefer_phone_overlaps(objects):
    """If a cell phone overlaps another box a lot, keep the phone."""
    phones = [o for o in objects if o["label"] == "cell phone"]
    if not phones:
        return objects
    kept = []
    for obj in objects:
        if obj["label"] == "cell phone":
            kept.append(obj)
            continue
        drop = False
        for phone in phones:
            if _iou(obj["box"], phone["box"]) >= 0.35:
                drop = True
                break
        if not drop:
            kept.append(obj)
    return kept


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def encode_snapshot(img, max_side=480, quality=70):
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.BILINEAR,
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def analyze_frame(image_file, hands=None):
    """
    Run YOLO on one frame and mark objects touched by hand landmarks.

    ``hands`` is a list of ``{"landmarks": [[x, y], ...]}`` with normalized
    coordinates (same space as the uploaded JPEG), from browser MediaPipe.
    """
    if hands is None:
        hands = []

    img = Image.open(image_file)
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    width, height = img.size
    rgb = np.array(img)

    model = _get_model()
    results = model.predict(
        source=rgb,
        conf=CONFIDENCE_MIN,
        imgsz=INFERENCE_IMGSZ,
        verbose=False,
    )

    objects = []
    for result in results:
        if result.boxes is None:
            continue
        names = result.names
        for box in result.boxes:
            label = names[int(box.cls[0])]
            if not _is_stealable(label):
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            nbox = [x1 / width, y1 / height, x2 / width, y2 / height]
            label = _refine_label(label, nbox)
            if label is None:
                continue
            objects.append(
                {
                    "label": label,
                    "confidence": round(float(box.conf[0]) * 100, 1),
                    "box": nbox,
                    "touched": False,
                }
            )

    objects = _prefer_phone_overlaps(objects)

    clean_hands = []
    for hand in hands:
        landmarks = hand.get("landmarks") or []
        pts = []
        for pt in landmarks:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            pts.append([float(pt[0]), float(pt[1])])
        if pts:
            clean_hands.append({"landmarks": pts})

    for obj in objects:
        obj["touched"] = any(
            _hand_touches_box(hand["landmarks"], obj["box"]) for hand in clean_hands
        )

    return {
        "objects": objects,
        "hands": clean_hands,
        "width": width,
        "height": height,
        "image": img,
    }
