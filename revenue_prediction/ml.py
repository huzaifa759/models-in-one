import logging

import pandas as pd
from prophet import Prophet  # trend + yearly seasonality
from sklearn.metrics import mean_squared_error  # error scoring

# quiet Prophet / CmdStan logs in Django console
for logger_name in ("cmdstanpy", "prophet", "matplotlib"):
    logging.getLogger(logger_name).setLevel(logging.ERROR)


def _prepare_dataframe(df):
    """Clean columns and sort by date."""
    df = df.copy()  # don't mutate the original upload
    df.columns = df.columns.str.strip()  # fix spaces in headers
    df.rename(columns={"revenue $": "revenue"}, inplace=True)  # simpler column name
    df["month"] = pd.to_datetime(df["month"])  # text -> real dates
    df = df.sort_values("month").reset_index(drop=True)  # oldest first
    return df


def _to_prophet_df(df):
    """Prophet expects ds (date) and y (value) columns."""
    return df.rename(columns={"month": "ds", "revenue": "y"})[["ds", "y"]]


def _build_prophet_model():
    """Monthly revenue: yearly pattern, no weekly/daily."""
    return Prophet(
        yearly_seasonality=True,   # August vs January pattern
        weekly_seasonality=False,  # not daily data
        daily_seasonality=False,
    )


def _rmse(actual, predicted):
    """Error metric in dollars."""
    pairs = [(a, p) for a, p in zip(actual, predicted) if p is not None]
    if not pairs:
        return None
    y_true, y_pred = zip(*pairs)
    mse = mean_squared_error(y_true, y_pred)  # mean squared error
    return float(mse ** 0.5)  # sqrt -> easier to read in dollars


def _future_month_labels(last_month, months_ahead):
    """Month labels like 2026-07 for the UI."""
    dates = pd.date_range(
        start=last_month + pd.DateOffset(months=1),
        periods=months_ahead,
        freq="MS",
    )
    return [d.strftime("%Y-%m") for d in dates]


def _build_chart_data(df, month_labels, fitted_preds, future_preds):
    """Labels + lines for the UI chart."""
    history_labels = df["month"].dt.strftime("%Y-%m").tolist()
    actual = [float(v) for v in df["revenue"].tolist()]

    model_line = [float(round(v, 2)) for v in fitted_preds]
    model_line += [float(round(v, 2)) for v in future_preds]

    actual_padded = actual + [None] * len(month_labels)  # gap after last actual month
    all_labels = history_labels + month_labels

    return {
        "labels": all_labels,
        "actual": actual_padded,
        "model_fit": model_line,
        "forecast_start": len(history_labels),  # index where forecast begins
    }


def predict_next_months(df, months_ahead=3):
    """Main entry point called from views.py."""
    df = _prepare_dataframe(df)  # clean CSV data
    month_labels = _future_month_labels(df["month"].iloc[-1], months_ahead)

    # hold out last N months to measure error
    split_point = len(df) - months_ahead if len(df) > months_ahead else len(df) - 1
    train_df = df.iloc[:split_point].copy()  # older rows
    test_df = df.iloc[split_point:].copy()   # recent rows for scoring

    # score Prophet on held-out months
    holdout_model = _build_prophet_model()
    holdout_model.fit(_to_prophet_df(train_df))
    holdout_future = pd.DataFrame({"ds": test_df["month"]})  # dates to predict
    holdout_forecast = holdout_model.predict(holdout_future)
    test_preds = holdout_forecast["yhat"].tolist()
    test_rmse = _rmse(test_df["revenue"].tolist(), test_preds)

    # train on all data for real forecast
    model = _build_prophet_model()
    model.fit(_to_prophet_df(df))
    future = model.make_future_dataframe(periods=months_ahead, freq="MS")  # add next months
    forecast = model.predict(future)

    # split Prophet output into history fit + future forecast
    history_count = len(df)
    fitted_preds = forecast.iloc[:history_count]["yhat"].tolist()
    future_preds = forecast.iloc[history_count:]["yhat"].tolist()

    results = [
        {
            "month": month,
            "predicted_revenue": float(round(pred, 2)),
        }
        for month, pred in zip(month_labels, future_preds)
    ]

    return {
        "predictions": results,
        "rmse": test_rmse,
        "chart": _build_chart_data(df, month_labels, fitted_preds, future_preds),
    }
