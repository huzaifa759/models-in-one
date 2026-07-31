from django.urls import path

from . import views

app_name = "finger_detection"

urlpatterns = [
    path("", views.live_view, name="upload"),
    path("detect/", views.detect_api, name="detect"),
]
