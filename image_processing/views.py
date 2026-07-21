import base64

from django.shortcuts import render

from .forms import ImageUploadForm
from .ml import analyze_image

MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def _image_data_url(image_file):
    name = image_file.name.lower()
    mime = "image/jpeg"
    for ext, content_type in MIME_BY_EXT.items():
        if name.endswith(ext):
            mime = content_type
            break
    image_file.seek(0)
    encoded = base64.b64encode(image_file.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def upload_view(request):
    form = ImageUploadForm()
    upload_info = None
    analysis_results = None
    image_data_url = None

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image_file = form.cleaned_data["image_file"]
            upload_info = {
                "filename": image_file.name,
                "size_kb": round(image_file.size / 1024, 1),
            }
            image_data_url = _image_data_url(image_file)
            image_file.seek(0)
            analysis_results = analyze_image(image_file)

    return render(
        request,
        "image_processing/upload.html",
        {
            "form": form,
            "upload_info": upload_info,
            "analysis_results": analysis_results,
            "image_data_url": image_data_url,
        },
    )
