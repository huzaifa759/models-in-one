from django import forms

ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB


class ImageUploadForm(forms.Form):
    image_file = forms.FileField(
        label="Image",
        help_text="Use Take photo (recommended on phone) or Choose from gallery.",
        required=False,
        widget=forms.FileInput(
            attrs={
                "accept": "image/*",
                "class": "image-file-input",
            }
        ),
    )

    def clean_image_file(self):
        uploaded = self.cleaned_data.get("image_file")
        if not uploaded:
            raise forms.ValidationError("Please take a photo or choose an image.")
        name = uploaded.name.lower()
        if not any(name.endswith(ext) for ext in ALLOWED_EXTENSIONS):
            raise forms.ValidationError(
                "Please upload a PNG, JPG, JPEG, WEBP, or BMP image."
            )
        if uploaded.size > MAX_UPLOAD_SIZE:
            raise forms.ValidationError("Image must be 10 MB or smaller.")
        return uploaded
