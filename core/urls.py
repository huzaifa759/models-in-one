"""
URL configuration for core project.

Each ML feature lives in its own app and is included under a path prefix.
"""
from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    # Landing page → /
    path("", include("dashboard.urls")),
    # Revenue prediction feature → /revenue/
    path("revenue/", include("revenue_prediction.urls")),
    # Image processing feature → /image/
    path("image/", include("image_processing.urls")),
    # Animal detection feature → /animals/
    path("animals/", include("animal_detection.urls")),
    # Finger counting feature → /fingers/
    path("fingers/", include("finger_detection.urls")),
    # Theft detection feature → /theft/
    path("theft/", include("theft_detection.urls")),
]
