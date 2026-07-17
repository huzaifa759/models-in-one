from django.urls import path

from . import views

# app_name lets us reverse URLs as "revenue_prediction:upload"
app_name = "revenue_prediction"

urlpatterns = [
    path("", views.upload_view, name="upload"),
]
