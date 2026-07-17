from django.shortcuts import render


def home(request):
    """Landing page — pick a feature from the sidebar to get started."""
    return render(request, "dashboard/home.html")
