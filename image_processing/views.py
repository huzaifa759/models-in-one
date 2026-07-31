from django.shortcuts import render

from .forms import ImageUploadForm
from .ml import analyze_image


def upload_view(request):
    form = ImageUploadForm()
    upload_info = None
    analysis_results = None
    preview_data_url = None

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image_file = form.cleaned_data["image_file"]
            upload_info = {
                "filename": image_file.name,
                "size_kb": round(image_file.size / 1024, 1),
            }
            analysis_results = analyze_image(image_file)
            preview_data_url = analysis_results.pop("preview_data_url")

    return render(
        request,
        "image_processing/upload.html",
        {
            "form": form,
            "upload_info": upload_info,
            "analysis_results": analysis_results,
            "preview_data_url": preview_data_url,
        },
    )
