from django.shortcuts import render

import requests

from .forms import AnimalDetectionForm
from .ml import detect_animals, load_image_from_url


def upload_view(request):
    form = AnimalDetectionForm()
    upload_info = None
    detection_results = None
    preview_data_url = None

    if request.method == "POST":
        form = AnimalDetectionForm(request.POST, request.FILES)
        if form.is_valid():
            image_file = form.cleaned_data.get("image_file")
            image_url = form.cleaned_data.get("image_url")

            if image_file:
                upload_info = {
                    "source": "upload",
                    "filename": image_file.name,
                    "size_kb": round(image_file.size / 1024, 1),
                }
                detection_results = detect_animals(image_file)
            else:
                upload_info = {
                    "source": "url",
                    "filename": image_url,
                    "size_kb": None,
                }
                try:
                    img = load_image_from_url(image_url)
                except ValueError as exc:
                    form.add_error("image_url", str(exc))
                except requests.RequestException as exc:
                    form.add_error("image_url", f"Could not download image: {exc}")
                except Exception as exc:
                    form.add_error("image_url", f"Could not load image: {exc}")
                else:
                    detection_results = detect_animals(img)

            if detection_results:
                preview_data_url = detection_results.pop("preview_data_url")

    return render(
        request,
        "animal_detection/upload.html",
        {
            "form": form,
            "upload_info": upload_info,
            "detection_results": detection_results,
            "preview_data_url": preview_data_url,
        },
    )
