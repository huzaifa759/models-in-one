import logging

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_POST

from .ml import detect_fingers

logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 5 * 1024 * 1024


def live_view(request):
    return render(request, "finger_detection/live.html")


@require_POST
def detect_api(request):
    frame = request.FILES.get("frame")
    if frame is None:
        return JsonResponse({"error": "No frame provided."}, status=400)
    if frame.size > MAX_FRAME_BYTES:
        return JsonResponse({"error": "Frame too large (5 MB max)."}, status=400)

    try:
        results = detect_fingers(frame)
    except FileNotFoundError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except Exception:
        logger.exception("Finger detection failed")
        return JsonResponse({"error": "Detection failed."}, status=500)

    return JsonResponse(results)
