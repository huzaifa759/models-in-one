import logging
from pathlib import Path

import numpy as np
from django.conf import settings
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

_model = None

CONFIDENCE_MIN = 0.5
# Matches the training resolution (HaGRID sample images are 384p)
INFERENCE_IMGSZ = 384

CLASS_TO_FINGERS = {
    "0_fingers": 0,
    "1_finger": 1,
    "2_fingers": 2,
    "3_fingers": 3,
    "4_fingers": 4,
    "5_fingers": 5,
}


def _weights_path():
    return Path(settings.BASE_DIR) / "finger_detection" / "weights" / "best.pt"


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


def detect_fingers(image_file):
    """
    Detect hands and count raised fingers in a single video frame.
    Returns normalized boxes so the client can scale them to any display size.
    """
    img = Image.open(image_file)
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    width, height = img.size

    model = _get_model()
    results = model.predict(
        source=np.array(img),
        conf=CONFIDENCE_MIN,
        imgsz=INFERENCE_IMGSZ,
        verbose=False,
    )

    hands = []
    total = 0
    for result in results:
        if result.boxes is None:
            continue
        names = result.names
        for box in result.boxes:
            label = names[int(box.cls[0])]
            fingers = CLASS_TO_FINGERS.get(label)
            if fingers is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            hands.append(
                {
                    "fingers": fingers,
                    "confidence": round(float(box.conf[0]) * 100, 1),
                    "box": [x1 / width, y1 / height, x2 / width, y2 / height],
                }
            )
            total += fingers

    return {"hands": hands, "total_fingers": total}
