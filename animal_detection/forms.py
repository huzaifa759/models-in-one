from urllib.parse import urlparse

from django import forms
from django.core.exceptions import ValidationError

ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


class AnimalDetectionForm(forms.Form):
    image_file = forms.FileField(
        label="Image",
        help_text="Upload a PNG, JPG, JPEG, WEBP, or BMP image.",
        required=False,
        widget=forms.FileInput(
            attrs={
                "accept": "image/*",
                "class": "image-file-input",
            }
        ),
    )
    image_url = forms.URLField(
        label="Image URL",
        help_text="Optional: link to a JPG/PNG image on the web.",
        required=False,
        widget=forms.URLInput(
            attrs={
                "class": "image-url-input",
                "placeholder": "https://example.com/cat.jpg",
            }
        ),
    )

    def clean(self):
        cleaned = super().clean()
        image_file = cleaned.get("image_file")
        image_url = cleaned.get("image_url")
        if not image_file and not image_url:
            raise ValidationError("Please upload an image or provide an image URL.")
        if image_file and image_url:
            raise ValidationError("Please use either a file upload or a URL, not both.")
        return cleaned

    def clean_image_file(self):
        uploaded = self.cleaned_data.get("image_file")
        if not uploaded:
            return uploaded
        name = uploaded.name.lower()
        if not any(name.endswith(ext) for ext in ALLOWED_EXTENSIONS):
            raise ValidationError(
                "Please upload a PNG, JPG, JPEG, WEBP, or BMP image."
            )
        if uploaded.size > MAX_UPLOAD_SIZE:
            raise ValidationError("Image must be 10 MB or smaller.")
        return uploaded

    def clean_image_url(self):
        url = self.cleaned_data.get("image_url")
        if not url:
            return url
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValidationError("Image URL must start with http:// or https://")
        return url
