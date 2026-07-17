import pandas as pd
from sklearn.linear_model import LinearRegression  # trend + seasonality model
from sklearn.metrics import mean_squared_error      # error scoring

SEASONAL_FEATURES = ["month_index", "month_num", "quarter"]  # model inputs


def _prepare_dataframe(df):
    """Clean columns and sort by date."""
    df = df.copy()  # don't mutate the original upload
    df.columns = df.columns.str.strip()  # fix spaces in headers
    df.rename(columns={"revenue $": "revenue"}, inplace=True)  # simpler column name
    df["month"] = pd.to_datetime(df["month"])  # text -> real dates
    df = df.sort_values("month").reset_index(drop=True)  # oldest first

    # seasonal features the model learns from
    df["month_index"] = range(len(df))  # 0, 1, 2... time position
    df["month_num"] = df["month"].dt.month  # 1-12, e.g. August vs January
    df["quarter"] = df["month"].dt.quarter  # Q1-Q4 seasonality
    return df


def _future_months(last_month, months_ahead):
    """Build next N calendar months."""
    dates = pd.date_range(
        start=last_month + pd.DateOffset(months=1),  # month after last row
        periods=months_ahead,  # how many months to predict
        freq="MS",  # month start dates
    )
    return dates, [d.strftime("%Y-%m") for d in dates]  # labels for UI


def _build_future_features(last_row, future_dates):
    """Feature rows for upcoming months."""
    rows = []
    last_index = int(last_row["month_index"])  # continue from last row
    for i, month in enumerate(future_dates, start=1):
        rows.append(
            {
                "month_index": last_index + i,  # next time step
                "month_num": month.month,       # which month of year
                "quarter": month.quarter,       # which quarter
            }
        )
    return pd.DataFrame(rows)


def _rmse(actual, predicted):
    """Error metric in dollars."""
    pairs = [(a, p) for a, p in zip(actual, predicted) if p is not None]
    if not pairs:
        return None
    y_true, y_pred = zip(*pairs)
    mse = mean_squared_error(y_true, y_pred)  # mean squared error
    return float(mse ** 0.5)  # sqrt -> easier to read in dollars


def _build_chart_data(df, month_labels, fitted_preds, future_preds):
    """Labels + lines for the UI chart."""
    history_labels = df["month"].dt.strftime("%Y-%m").tolist()
    actual = [float(v) for v in df["revenue"].tolist()]

    # model line: fitted history + forecast future
    regression_line = [float(round(v, 2)) for v in fitted_preds]
    regression_line += [float(round(v, 2)) for v in future_preds]

    actual_padded = actual + [None] * len(month_labels)  # gap after last actual month
    all_labels = history_labels + month_labels

    return {
        "labels": all_labels,
        "actual": actual_padded,
        "regression": regression_line,
        "forecast_start": len(history_labels),  # index where forecast begins
    }


def predict_next_months(df, months_ahead=3):
    """Main entry point called from views.py."""
    df = _prepare_dataframe(df)  # clean + add seasonal features
    future_dates, month_labels = _future_months(df["month"].iloc[-1], months_ahead)
    last_row = df.iloc[-1]

    # hold out last N months to measure error
    split_point = len(df) - months_ahead if len(df) > months_ahead else len(df) - 1
    train_df = df.iloc[:split_point].copy()  # older rows
    test_df = df.iloc[split_point:].copy()   # recent rows for scoring

    # score model on held-out months
    holdout_model = LinearRegression()
    holdout_model.fit(train_df[SEASONAL_FEATURES], train_df["revenue"])
    test_preds = holdout_model.predict(test_df[SEASONAL_FEATURES]).tolist()
    test_rmse = _rmse(test_df["revenue"].tolist(), test_preds)

    # train on all data for real forecast
    model = LinearRegression()
    model.fit(df[SEASONAL_FEATURES], df["revenue"])

    fitted_preds = model.predict(df[SEASONAL_FEATURES]).tolist()  # line through history
    future_X = _build_future_features(last_row, future_dates)     # inputs for next months
    future_preds = model.predict(future_X).tolist()               # next 3 month values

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
