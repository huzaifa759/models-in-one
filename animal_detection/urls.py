from django.urls import path

from . import views

app_name = "animal_detection"

urlpatterns = [
    path("", views.upload_view, name="upload"),
]
