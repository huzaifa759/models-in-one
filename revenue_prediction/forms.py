from django import forms


class CSVUploadForm(forms.Form):
    """
    Simple form with a single file field.

    We validate that the uploaded file ends with .csv so the view
    can safely pass it to pandas. The file itself is never saved —
    Django keeps it in memory (or a temp buffer) via request.FILES.
    """

    csv_file = forms.FileField(
        label="Upload CSV file",
        help_text="Only .csv files are accepted.",
    )

    def clean_csv_file(self):
        uploaded = self.cleaned_data["csv_file"]
        if not uploaded.name.lower().endswith(".csv"):
            raise forms.ValidationError("Please upload a .csv file.")
        return uploaded
