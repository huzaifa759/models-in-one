import base64
import io
import logging
import os
import re
from operator import add, mul, sub, truediv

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

_reader = None

MAX_IMAGE_SIDE = 1600
PREVIEW_MAX_SIDE = 480
PREVIEW_JPEG_QUALITY = 60
MATH_CONFIDENCE_MIN = 0.6
OCR_WORD_CONFIDENCE_MIN = 0.45
INK_RATIO_MIN = 0.025
PHANTOM_DIGITS_INK_MIN = 0.06
PHANTOM_DIGITS_CONFIDENCE = 0.82
_OPS = {
    "+": (1, add),
    "-": (1, sub),
    "*": (2, mul),
    "/": (2, truediv),
}


def _get_reader():
    global _reader
    if _reader is None:
        from paddleocr import PaddleOCR

        for logger_name in ("ppocr", "paddle"):
            logging.getLogger(logger_name).setLevel(logging.ERROR)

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
    """Open image, fix EXIF rotation, and cap size for large phone photos."""
    img = Image.open(image_file)
    img.draft("RGB", (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    return img


def _preview_data_url(img):
    """Small JPEG for browser preview/overlay (avoids mobile OOM)."""
    preview = img.copy()
    preview.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=PREVIEW_JPEG_QUALITY, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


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


def _ink_ratio(bgr, bbox):
    """Fraction of bbox pixels that look like ink (dark strokes vs paper)."""
    x1, y1, x2, y2 = bbox
    h, w = bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    region = bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    threshold = min(200, float(np.percentile(gray, 45)))
    return float(np.mean(gray < threshold))


def _should_drop_phantom_word(confidence, ink_ratio, text):
    """
    Drop OCR reads with little real ink — common on blank paper, bleed-through,
    or grain amplified by CLAHE/sharpen (e.g. phantom '920' on an empty area).
    """
    compact = re.sub(r"\s+", "", text or "")
    if not compact:
        return True
    if confidence < OCR_WORD_CONFIDENCE_MIN:
        return True

    digits_only = bool(re.fullmatch(r"[\d.,]+", compact))
    if digits_only and len(compact) >= 2:
        if ink_ratio < PHANTOM_DIGITS_INK_MIN:
            return True
        if ink_ratio < 0.10 and confidence < PHANTOM_DIGITS_CONFIDENCE:
            return True

    if ink_ratio < INK_RATIO_MIN and confidence < 0.72:
        return True
    return False


def _filter_phantom_words(words, bgr):
    """Remove low-confidence OCR hits that lack enough ink in the image region."""
    kept = []
    for word in words:
        ink = _ink_ratio(bgr, word["bbox"])
        if _should_drop_phantom_word(word["confidence"], ink, word["text"]):
            continue
        kept.append(word)
    return kept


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


def _group_word_lines(words, y_tolerance_ratio=0.55):
    """Group OCR words into left-to-right line lists by y proximity."""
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

    for group in line_groups:
        group.sort(key=lambda w: w["bbox"][0])
    return line_groups


def _group_into_lines(words, y_tolerance_ratio=0.55):
    """Merge word-level OCR results into one block per text line."""
    lines = []
    for group in _group_word_lines(words, y_tolerance_ratio):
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


_DIVISION_CHARS = ("÷", "∕", "⁄", "／", "➗")
_MULTIPLY_CHARS = ("×", "✕", "✖")


def _is_math_line(text):
    """True if text looks like an arithmetic expression or equation."""
    if not text:
        return False
    compact = re.sub(r"\s+", "", text)
    if not re.search(r"\d", compact):
        return False
    if not re.search(r"[+\-*/×÷xX=∕⁄／➗]", compact):
        return False
    if re.search(r"\d:\d", compact):
        return True
    non_math = re.sub(r"[\d+\-*/×÷xX().,=?¿∕⁄／➗]", "", compact)
    return len(non_math) <= max(1, len(compact) // 4)


def _assemble_math_expression(words_in_line):
    """Join OCR words left-to-right without spaces for math parsing."""
    ordered = sorted(words_in_line, key=lambda w: w["bbox"][0])
    return "".join(w["text"] for w in ordered if w.get("text"))


def _normalize_math_text(raw):
    """Fix common OCR/handwriting operator and digit confusions."""
    text = re.sub(r"\s+", "", (raw or "").strip())
    for ch in _MULTIPLY_CHARS:
        text = text.replace(ch, "*")
    for ch in _DIVISION_CHARS:
        text = text.replace(ch, "/")
    text = text.replace("·", "*").replace("−", "-")
    text = re.sub(r"(?<=[\d)])[xX](?=[\d(])", "*", text)
    text = re.sub(r"(?<=[\d)]):(?=[\d(])", "/", text)
    text = re.sub(r"(?<=[\d+\-*/(.=])[Oo](?=[\d+\-*/).=]|$)", "0", text)
    text = re.sub(r"^[Oo](?=[\d.])", "0", text)
    text = re.sub(r"(?<=[\d.])[Oo](?=$|[+\-*/)=.])", "0", text)
    text = re.sub(r"(?<=[\d+\-*/(.=])[lI](?=[\d+\-*/).=]|$)", "1", text)
    text = re.sub(r"^[lI](?=[\d.])", "1", text)
    text = re.sub(r"(?<=[\d.])[lI](?=$|[+\-*/)=.])", "1", text)
    return text


def _tokenize_expression(expr):
    """Tokenize a normalized arithmetic expression (numbers, ops, parens)."""
    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+-*/()":
            tokens.append(ch)
            i += 1
            continue
        if ch in _DIVISION_CHARS:
            tokens.append("/")
            i += 1
            continue
        if ch in _MULTIPLY_CHARS:
            tokens.append("*")
            i += 1
            continue
        if ch.isdigit() or ch == ".":
            j = i + 1
            while j < n and (expr[j].isdigit() or expr[j] == "."):
                j += 1
            tokens.append(expr[i:j])
            i = j
            continue
        raise ValueError(f"Unexpected character: {ch}")
    return tokens


def _apply_unary_minuses(tokens):
    """Turn unary minus into a signed number or explicit 0 - operand."""
    result = []
    prev = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-" and (prev is None or prev in "+-*/("):
            if i + 1 < len(tokens) and re.fullmatch(r"\d+(\.\d+)?", tokens[i + 1]):
                result.append("-" + tokens[i + 1])
                i += 2
                prev = result[-1]
                continue
            result.extend(["0", "-"])
            prev = "-"
            i += 1
            continue
        result.append(tok)
        prev = tok
        i += 1
    return result


def _to_rpn(tokens):
    """Shunting-yard: infix tokens -> reverse Polish notation."""
    output = []
    stack = []
    for tok in tokens:
        if re.fullmatch(r"-?\d+(\.\d+)?", tok):
            output.append(tok)
        elif tok in _OPS:
            while (
                stack
                and stack[-1] in _OPS
                and _OPS[stack[-1]][0] >= _OPS[tok][0]
            ):
                output.append(stack.pop())
            stack.append(tok)
        elif tok == "(":
            stack.append(tok)
        elif tok == ")":
            while stack and stack[-1] != "(":
                output.append(stack.pop())
            if not stack:
                raise ValueError("Mismatched parentheses")
            stack.pop()
        else:
            raise ValueError(f"Invalid token: {tok}")
    while stack:
        top = stack.pop()
        if top in "()":
            raise ValueError("Mismatched parentheses")
        output.append(top)
    return output


def _eval_rpn(rpn):
    stack = []
    for tok in rpn:
        if tok in _OPS:
            if len(stack) < 2:
                raise ValueError("Invalid expression")
            right = stack.pop()
            left = stack.pop()
            if tok == "/" and right == 0:
                raise ZeroDivisionError("Division by zero")
            stack.append(_OPS[tok][1](left, right))
        else:
            stack.append(float(tok))
    if len(stack) != 1:
        raise ValueError("Invalid expression")
    return stack[0]


def _format_math_result(value):
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return int(value)
    if isinstance(value, float):
        return round(value, 10)
    return value


def _evaluate_expression(expr):
    """
    Safely evaluate an arithmetic expression with BODMAS precedence.
    Supports +, -, *, /, parentheses, decimals, unary minus, and '=?' format.
    """
    original = (expr or "").strip()
    normalized = _normalize_math_text(original)
    if not normalized:
        return {
            "expression": original,
            "normalized": "",
            "result": None,
            "error": "Invalid expression",
        }

    left_side = normalized
    if "=" in normalized:
        left_side = normalized.split("=", 1)[0]
        left_side = left_side.replace("?", "").replace("¿", "")
    left_side = left_side.replace("?", "").replace("¿", "")

    if not left_side or not re.search(r"\d", left_side):
        return {
            "expression": original,
            "normalized": left_side,
            "result": None,
            "error": "Invalid expression",
        }

    try:
        tokens = _tokenize_expression(left_side)
        tokens = _apply_unary_minuses(tokens)
        if not tokens:
            raise ValueError("Empty expression")
        result = _format_math_result(_eval_rpn(_to_rpn(tokens)))
        return {
            "expression": original,
            "normalized": left_side,
            "result": result,
            "error": None,
        }
    except ZeroDivisionError:
        return {
            "expression": original,
            "normalized": left_side,
            "result": None,
            "error": "Division by zero",
        }
    except (ValueError, TypeError, IndexError):
        return {
            "expression": original,
            "normalized": left_side,
            "result": None,
            "error": "Invalid expression",
        }


def _extract_equations(words):
    """Detect math lines from OCR words and evaluate them."""
    equations = []
    for group in _group_word_lines(words):
        line_text = " ".join(w["text"] for w in group if w.get("text")).strip()
        assembled = _assemble_math_expression(group)
        candidate = assembled or line_text
        if not _is_math_line(candidate) and not _is_math_line(line_text):
            continue

        confidence = round(
            sum(w["confidence"] for w in group) / len(group), 2
        )
        x1 = min(w["bbox"][0] for w in group)
        y1 = min(w["bbox"][1] for w in group)
        x2 = max(w["bbox"][2] for w in group)
        y2 = max(w["bbox"][3] for w in group)
        bbox = [x1, y1, x2, y2]

        if confidence < MATH_CONFIDENCE_MIN:
            equations.append(
                {
                    "line_text": line_text,
                    "expression": _normalize_math_text(candidate),
                    "result": None,
                    "confidence": confidence,
                    "bbox": bbox,
                    "error": "Low OCR confidence",
                }
            )
            continue

        evaluated = _evaluate_expression(candidate)
        equations.append(
            {
                "line_text": line_text,
                "expression": evaluated["normalized"] or evaluated["expression"],
                "result": evaluated["result"],
                "confidence": confidence,
                "bbox": bbox,
                "error": evaluated["error"],
            }
        )
    return equations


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


def _bbox_size(bbox):
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def analyze_image(image_file):
    """Analyze an uploaded image and return JSON-serializable results."""
    img = _load_image(image_file)
    preview_data_url = _preview_data_url(img)
    bgr = _pil_to_bgr(img)

    metadata = _extract_metadata(img)
    metadata["dominant_colors"] = _extract_dominant_colors(img)

    ocr_input, scale = _preprocess_for_ocr(bgr)
    words = _filter_phantom_words(_run_ocr(ocr_input, scale), bgr)
    text_blocks = _group_into_lines(words)

    for block in text_blocks:
        block["color"] = _ink_color(bgr, block["bbox"])
        block["bbox_w"], block["bbox_h"] = _bbox_size(block["bbox"])

    full_text = "\n".join(block["text"] for block in text_blocks)
    shapes = _detect_shapes(bgr)
    for shape in shapes:
        shape["bbox_w"], shape["bbox_h"] = _bbox_size(shape["bbox"])

    equations = _extract_equations(words)
    for eq in equations:
        eq["bbox_w"], eq["bbox_h"] = _bbox_size(eq["bbox"])

    return {
        "image": metadata,
        "text_blocks": text_blocks,
        "shapes": shapes,
        "equations": equations,
        "full_text": full_text,
        "preview_data_url": preview_data_url,
    }
