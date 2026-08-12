import json
import logging

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_POST

from .ml import HAND_CONNECTIONS, analyze_frame, encode_snapshot
from .tracker import update_session

logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 5 * 1024 * 1024


def live_view(request):
    return render(request, "theft_detection/live.html")


def _parse_hands(raw):
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return data


@require_POST
def detect_api(request):
    frame = request.FILES.get("frame")
    if frame is None:
        return JsonResponse({"error": "No frame provided."}, status=400)
    if frame.size > MAX_FRAME_BYTES:
        return JsonResponse({"error": "Frame too large (5 MB max)."}, status=400)

    if not request.session.session_key:
        request.session.create()

    hands = _parse_hands(request.POST.get("hands", "[]"))

    try:
        analysis = analyze_frame(frame, hands=hands)
    except Exception:
        logger.exception("Theft detection failed")
        return JsonResponse({"error": "Detection failed."}, status=500)

    objects, alert_label = update_session(
        request.session.session_key,
        analysis["objects"],
        hands=analysis["hands"],
    )

    payload = {
        "objects": objects,
        "hands": analysis["hands"],
        "hand_connections": HAND_CONNECTIONS,
        "alert": alert_label is not None,
        "alert_label": alert_label,
        "snapshot_data_url": None,
    }
    if alert_label is not None:
        payload["snapshot_data_url"] = encode_snapshot(analysis["image"])

    return JsonResponse(payload)
