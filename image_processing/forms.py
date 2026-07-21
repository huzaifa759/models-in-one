from django import forms

ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB


class ImageUploadForm(forms.Form):
    image_file = forms.FileField(
        label="Capture or upload an image",
        help_text="Take a photo of a page or choose an image file (max 10 MB).",
        widget=forms.FileInput(
            attrs={
                "accept": "image/*",
                "capture": "environment",
            }
        ),
    )

    def clean_image_file(self):
        uploaded = self.cleaned_data["image_file"]
        name = uploaded.name.lower()
        if not any(name.endswith(ext) for ext in ALLOWED_EXTENSIONS):
            raise forms.ValidationError(
                "Please upload a PNG, JPG, JPEG, WEBP, or BMP image."
            )
        if uploaded.size > MAX_UPLOAD_SIZE:
            raise forms.ValidationError("Image must be 10 MB or smaller.")
        return uploaded
