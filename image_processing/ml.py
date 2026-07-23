import logging
import os

# Paddle 3.x on Windows: disable OneDNN to avoid fused_conv2d runtime errors
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_onednn"] = "0"
os.environ["FLAGS_use_onednn"] = "0"

import cv2
import numpy as np
from PIL import Image, ImageOps

# imgaug (PaddleOCR dependency) expects np.sctypes, removed in NumPy 2.x
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "others": [bool, object, str, bytes],
    }

from paddleocr import PaddleOCR

for logger_name in ("ppocr", "paddle"):
    logging.getLogger(logger_name).setLevel(logging.ERROR)

_reader = None


def _get_reader():
    global _reader
    if _reader is None:
        _reader = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            use_gpu=False,
            show_log=False,
            enable_mkldnn=False,
            ir_optim=False,
            ocr_version="PP-OCRv4",
            det_limit_side_len=1920,
            rec_batch_num=6,
        )
    return _reader


def _load_image(image_file):
    """Open image and fix phone EXIF rotation."""
    img = Image.open(image_file)
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _pil_to_bgr(img):
    rgb = np.array(img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _extract_metadata(img):
    width, height = img.size
    aspect_ratio = round(width / height, 2) if height else 0
    return {
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "format": img.format or "UNKNOWN",
    }


def _bgr_to_hex(bgr):
    b, g, r = (int(c) for c in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def _extract_dominant_colors(img, k=5):
    """k-means on downsampled pixels for dominant palette."""
    small = img.resize((100, 100))
    pixels = np.array(small).reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )

    counts = np.bincount(labels.flatten())
    order = counts.argsort()[::-1]
    colors = []
    for idx in order:
        r, g, b = centers[idx].astype(int)
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        if hex_color not in colors:
            colors.append(hex_color)
    return colors


def _preprocess_for_ocr(bgr):
    """Enhance page photos for handwriting/print OCR. Returns (image, scale)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = 1.0
    min_dim = min(gray.shape)
    if min_dim < 1400:
        scale = 1400 / min_dim
        gray = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(filtered)

    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR), scale


def _bbox_from_polygon(polygon):
    """Convert OCR polygon to [x1, y1, x2, y2]."""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def _scale_bbox(bbox, scale):
    if scale == 1.0:
        return bbox
    return [int(round(coord / scale)) for coord in bbox]


def _ink_color(bgr, bbox):
    """Sample ink color from a text region, ignoring paper background."""
    x1, y1, x2, y2 = bbox
    h, w = bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return "#000000"

    region = bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    threshold = min(200, float(np.percentile(gray, 45)))
    ink_mask = gray < threshold

    if not np.any(ink_mask):
        median = np.median(region.reshape(-1, 3), axis=0)
        return _bgr_to_hex(median)

    ink_pixels = region[ink_mask]
    median = np.median(ink_pixels, axis=0)
    return _bgr_to_hex(median)


def _group_into_lines(words, y_tolerance_ratio=0.55):
    """Merge word-level OCR results into one block per text line."""
    if not words:
        return []

    items = []
    for word in words:
        bbox = word["bbox"]
        y_center = (bbox[1] + bbox[3]) / 2
        items.append({**word, "y_center": y_center, "height": bbox[3] - bbox[1]})

    items.sort(key=lambda item: (item["y_center"], item["bbox"][0]))

    line_groups = []
    current = [items[0]]
    heights = [items[0]["height"]]

    for item in items[1:]:
        avg_height = sum(heights) / len(heights)
        line_y = sum(w["y_center"] for w in current) / len(current)
        if abs(item["y_center"] - line_y) <= avg_height * y_tolerance_ratio:
            current.append(item)
            heights.append(item["height"])
        else:
            line_groups.append(current)
            current = [item]
            heights = [item["height"]]
    line_groups.append(current)

    lines = []
    for group in line_groups:
        group.sort(key=lambda w: w["bbox"][0])
        text = " ".join(w["text"] for w in group if w["text"]).strip()
        if not text:
            continue
        x1 = min(w["bbox"][0] for w in group)
        y1 = min(w["bbox"][1] for w in group)
        x2 = max(w["bbox"][2] for w in group)
        y2 = max(w["bbox"][3] for w in group)
        confidence = round(sum(w["confidence"] for w in group) / len(group), 2)
        lines.append(
            {
                "text": text,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
            }
        )
    return lines


def _run_ocr(bgr, scale):
    reader = _get_reader()
    results = reader.ocr(bgr, cls=True)
    if not results or not results[0]:
        return []

    words = []
    for item in results[0]:
        if not item or len(item) < 2:
            continue
        polygon, (text, confidence) = item
        cleaned = text.strip()
        if not cleaned:
            continue
        bbox = _scale_bbox(_bbox_from_polygon(polygon), scale)
        words.append(
            {
                "text": cleaned,
                "confidence": round(float(confidence), 2),
                "bbox": bbox,
            }
        )
    return words


def _classify_shape(approx, area):
    vertices = len(approx)
    if vertices == 3:
        return "triangle"
    if vertices == 4:
        x, y, w, h = cv2.boundingRect(approx)
        aspect = w / h if h else 0
        if 0.85 <= aspect <= 1.15:
            return "square"
        return "rectangle"
    if vertices >= 8:
        perimeter = cv2.arcLength(approx, True)
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity > 0.75:
                return "circle"
    return "polygon"


def _region_color(bgr, x, y, w, h):
    h_img, w_img = bgr.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)
    if x2 <= x1 or y2 <= y1:
        return "#000000"
    region = bgr[y1:y2, x1:x2]
    median = np.median(region.reshape(-1, 3), axis=0)
    return _bgr_to_hex(median)


def _detect_shapes(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_area = bgr.shape[0] * bgr.shape[1]
    min_area = img_area * 0.001
    max_area = img_area * 0.5
    shapes = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter < 20:
            continue

        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        x, y, w, h = cv2.boundingRect(contour)
        shape_type = _classify_shape(approx, area)

        if shape_type == "polygon" and len(approx) == 2:
            shape_type = "line"

        shapes.append(
            {
                "type": shape_type,
                "bbox": [int(x), int(y), int(x + w), int(y + h)],
                "area": int(area),
                "vertices": len(approx),
                "color": _region_color(bgr, x, y, w, h),
            }
        )

    shapes.sort(key=lambda s: s["area"], reverse=True)
    return shapes[:20]


def analyze_image(image_file):
    """Analyze an uploaded image and return JSON-serializable results."""
    img = _load_image(image_file)
    bgr = _pil_to_bgr(img)

    metadata = _extract_metadata(img)
    metadata["dominant_colors"] = _extract_dominant_colors(img)

    ocr_input, scale = _preprocess_for_ocr(bgr)
    words = _run_ocr(ocr_input, scale)
    text_blocks = _group_into_lines(words)

    for block in text_blocks:
        block["color"] = _ink_color(bgr, block["bbox"])

    full_text = "\n".join(block["text"] for block in text_blocks)
    shapes = _detect_shapes(bgr)

    return {
        "image": metadata,
        "text_blocks": text_blocks,
        "shapes": shapes,
        "full_text": full_text,
    }
