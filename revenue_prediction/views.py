import pandas as pd
from django.shortcuts import render

from .forms import CSVUploadForm
from .ml import predict_next_months

def upload_view(request):
    form = CSVUploadForm()
    upload_info = None 
    prediction_results = None

    if request.method == "POST":
        form = CSVUploadForm(request.POST, request.FILES)
        if form.is_valid():
            csv_file = form.cleaned_data["csv_file"]
            df = pd.read_csv(csv_file)

            upload_info = {
                "filename": csv_file.name,
                "row_count": len(df),
            }
            prediction_results = predict_next_months(df, months_ahead=3)

    return render(
        request,
        "revenue_prediction/upload.html",
        {
            "form": form,
            "upload_info": upload_info,
            "prediction_results": prediction_results,
        },
    )
