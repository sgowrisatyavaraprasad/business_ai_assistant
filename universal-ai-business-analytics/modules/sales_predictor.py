"""Machine learning & time-series sales forecasting module with strict chronological validation."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modules.data_mapper import get_standardized_frame
from modules.feature_engineering import (
    aggregate_time_series,
    build_single_future_row,
    build_supervised_features,
)
from utils.validators import sanitize_filename, validate_forecast_history

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute MAE, RMSE, WAPE (%), and R² safely."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    denom = float(np.sum(np.abs(yt)))
    wape = float((np.sum(np.abs(yt - yp)) / denom) * 100.0) if denom > 1e-9 else None
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 1e-9 else None
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "wape": round(wape, 2) if wape is not None else None,
        "r2": round(r2, 3) if r2 is not None else None,
    }


def _baseline_predict(train_y: np.ndarray, horizon: int, seasonal_period: int = 7) -> np.ndarray:
    """Simple transparent baseline: Seasonal Naive when enough history exists, else Moving Average."""
    if len(train_y) >= seasonal_period * 2 and seasonal_period > 1:
        pattern = train_y[-seasonal_period:]
        reps = int(np.ceil(horizon / seasonal_period))
        return np.tile(pattern, reps)[:horizon].astype(float)
    window = min(len(train_y), max(1, min(7, seasonal_period)))
    mean_val = float(np.mean(train_y[-window:]))
    return np.full(horizon, mean_val, dtype=float)


def _fit_ets_model(train_y: np.ndarray, seasonal_period: int = 7) -> Tuple[Any, str]:
    """Fit Statsmodels Exponential Smoothing (Holt-Winters / Holt / SES) safely."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    s = pd.Series(train_y, dtype=float)
    if len(s) >= seasonal_period * 2 and seasonal_period > 1:
        try:
            model = ExponentialSmoothing(
                s,
                trend="add",
                seasonal="add",
                seasonal_periods=seasonal_period,
                initialization_method="estimated",
            ).fit(optimized=True)
            return model, f"Exponential Smoothing (Holt-Winters, s={seasonal_period})"
        except Exception:
            pass
    if len(s) >= 8:
        try:
            model = ExponentialSmoothing(s, trend="add", seasonal=None, initialization_method="estimated").fit(
                optimized=True
            )
            return model, "Exponential Smoothing (Holt Trend)"
        except Exception:
            pass
    model = ExponentialSmoothing(s, trend=None, seasonal=None, initialization_method="estimated").fit(optimized=True)
    return model, "Exponential Smoothing (Simple)"


def _recursive_ml_forecast(
    model: Any,
    history_y: List[float],
    future_dates: List[pd.Timestamp],
    lags: List[int],
    windows: List[int],
    origin: pd.Timestamp,
    feature_cols: List[str],
    freq: str,
    allow_negative: bool = False,
) -> np.ndarray:
    """Recursively predict multi-step horizons using ONLY past/already-predicted values."""
    hist = list(history_y)
    preds: List[float] = []
    for dt in future_dates:
        row_x = build_single_future_row(dt, hist, lags, windows, origin, feature_cols, freq=freq)
        pred = float(model.predict(row_x)[0])
        if not np.isfinite(pred):
            pred = float(np.mean(hist[-min(len(hist), 7):])) if hist else 0.0
        if not allow_negative:
            pred = max(0.0, pred)
        preds.append(pred)
        hist.append(pred)
    return np.asarray(preds, dtype=float)


def _select_frequency_and_horizon(ts_daily_len: int, date_span_days: int) -> str:
    """Determine best default forecasting granularity based on span and observed days."""
    if ts_daily_len >= 30:
        return "D"
    if date_span_days >= 56:
        return "W-MON"
    return "D"


def train_and_forecast_sales(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    missing_date_policy: str = "leave_gaps",
    freq: Optional[str] = None,
    horizon_days: int = 30,
    allow_negative: bool = False,
    save_model: bool = True,
    dataset_label: str = "business",
    target_col: str = "revenue",
) -> Dict[str, Any]:
    """Train, chronologically validate, compare, select, save, and forecast future sales.

    NEVER uses random train-test splitting. Compares ML models + ETS against a naive baseline.
    """
    std = get_standardized_frame(df, mapping)
    if "date" not in std.columns or not std["date"].notna().any():
        return {
            "available": False,
            "reason": "No valid Date column is mapped. Chronological sales prediction requires transaction dates.",
        }
    if target_col not in std.columns or not std[target_col].notna().any():
        return {
            "available": False,
            "reason": f"Target column '{target_col}' is missing or empty.",
        }

    # Check daily series first to guide automatic granularity
    daily_ts, daily_gap = aggregate_time_series(std, target_col=target_col, freq="D", missing_date_policy=missing_date_policy)
    if daily_ts.empty:
        return {"available": False, "reason": "No valid dated sales rows remain after parsing dates."}

    span_days = int((daily_ts["ds"].max() - daily_ts["ds"].min()).days) + 1
    chosen_freq = freq or _select_frequency_and_horizon(len(daily_ts), span_days)
    ts, gap_report = aggregate_time_series(std, target_col=target_col, freq=chosen_freq, missing_date_policy=missing_date_policy)

    ok_hist, hist_msg = validate_forecast_history(len(ts), freq="MS" if chosen_freq == "MS" else ("W" if chosen_freq.startswith("W") else "D"))
    if not ok_hist:
        # Try coarser frequency automatically if user left freq=None
        if freq is None and chosen_freq == "D" and span_days >= 56:
            chosen_freq = "W-MON"
            ts, gap_report = aggregate_time_series(std, target_col=target_col, freq=chosen_freq, missing_date_policy=missing_date_policy)
            ok_hist, hist_msg = validate_forecast_history(len(ts), freq="W")
        if not ok_hist:
            return {"available": False, "reason": hist_msg, "gap_report": gap_report}

    warnings: List[str] = []
    if hist_msg:
        warnings.append(hist_msg)
    if gap_report["missing_periods"] > 0 and gap_report["missing_date_policy"] == "leave_gaps":
        warnings.append(
            f"Detected {gap_report['missing_periods']} missing date(s) ({gap_report['missing_pct']:.1f}% of range). "
            "Missing dates were NOT assumed to be zero sales; choose a missing-date policy if those days were truly closed/zero."
        )

    # Seasonal period by frequency
    if chosen_freq == "D":
        seasonal_period = 7
        horizon_steps = max(horizon_days, 30)
        pd_freq = "D"
    elif chosen_freq.startswith("W"):
        seasonal_period = 4
        horizon_steps = max(int(np.ceil(horizon_days / 7.0)), 5)
        pd_freq = "W-MON"
    else:
        seasonal_period = 12
        horizon_steps = max(int(np.ceil(horizon_days / 30.0)), 3)
        pd_freq = "MS"

    # Build leak-free supervised features
    supervised, feature_cols, lags, windows, origin = build_supervised_features(ts, freq=chosen_freq)
    if len(supervised) < 8:
        return {
            "available": False,
            "reason": (
                f"After constructing lag/rolling features, only {len(supervised)} rows remain. "
                "More historical periods are needed to perform chronological validation."
            ),
            "gap_report": gap_report,
        }

    # Chronological holdout split (last ~20%, bounded safely)
    val_size = max(3, min(int(round(len(supervised) * 0.20)), 30 if chosen_freq == "D" else 12))
    if len(supervised) - val_size < 5:
        val_size = max(2, len(supervised) // 4)

    train_sup = supervised.iloc[:-val_size].copy()
    val_sup = supervised.iloc[-val_size:].copy()

    X_train = train_sup[feature_cols]
    y_train = train_sup["y"].values.astype(float)
    X_val = val_sup[feature_cols]
    y_val = val_sup["y"].values.astype(float)
    val_dates = pd.to_datetime(val_sup["ds"]).tolist()

    # Align raw series train portion for pure time-series models (baseline + ETS)
    val_start_date = val_dates[0]
    raw_train = ts[ts["ds"] < val_start_date]["y"].values.astype(float)
    if len(raw_train) < 3:
        raw_train = y_train.copy()

    # Define candidate models
    candidate_defs: Dict[str, Any] = {
        "Linear Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=8, min_samples_leaf=2, random_state=42, n_jobs=1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.06, max_depth=3, random_state=42
        ),
    }

    comparison_rows: List[Dict[str, Any]] = []
    val_predictions: Dict[str, np.ndarray] = {}
    fitted_objects: Dict[str, Any] = {}

    # 1. Baseline forecast
    base_name = (
        f"Baseline (Seasonal Naive, s={seasonal_period})"
        if len(raw_train) >= seasonal_period * 2
        else "Baseline (Moving Average)"
    )
    base_pred = _baseline_predict(raw_train, len(y_val), seasonal_period=seasonal_period)
    if not allow_negative:
        base_pred = np.maximum(0.0, base_pred)
    base_metrics = compute_metrics(y_val, base_pred)
    comparison_rows.append({"model_name": base_name, "kind": "baseline", **base_metrics})
    val_predictions[base_name] = base_pred

    # 2. Supervised ML models (evaluated strictly on chronological holdout)
    for name, estimator in candidate_defs.items():
        try:
            estimator.fit(X_train, y_train)
            # Recursive out-of-sample forecast across validation window so no future lag leaks
            pred_val = _recursive_ml_forecast(
                estimator,
                raw_train.tolist(),
                val_dates,
                lags,
                windows,
                origin,
                feature_cols,
                freq=chosen_freq,
                allow_negative=allow_negative,
            )
            m = compute_metrics(y_val, pred_val)
            comparison_rows.append({"model_name": name, "kind": "ml", **m})
            val_predictions[name] = pred_val
            fitted_objects[name] = estimator
        except Exception as exc:
            warnings.append(f"Model '{name}' failed during validation and was skipped: {exc}")

    # 3. Statsmodels Exponential Smoothing
    try:
        ets_val_model, ets_label = _fit_ets_model(raw_train, seasonal_period=seasonal_period)
        ets_pred = np.asarray(ets_val_model.forecast(len(y_val)), dtype=float)
        if not np.all(np.isfinite(ets_pred)):
            raise ValueError("Non-finite ETS forecast")
        if not allow_negative:
            ets_pred = np.maximum(0.0, ets_pred)
        m_ets = compute_metrics(y_val, ets_pred)
        comparison_rows.append({"model_name": ets_label, "kind": "timeseries", **m_ets})
        val_predictions[ets_label] = ets_pred
        fitted_objects[ets_label] = "ets_refit"
    except Exception as exc:
        warnings.append(f"Exponential Smoothing could not be fitted on this series: {exc}")

    # Rank models strictly by lowest holdout WAPE (fallback RMSE)
    def _sort_key(row: Dict[str, Any]) -> Tuple[float, float]:
        w = row["wape"] if row["wape"] is not None else float("inf")
        r = row["rmse"] if row["rmse"] is not None else float("inf")
        return (w, r)

    comparison_rows.sort(key=_sort_key)
    for idx, row in enumerate(comparison_rows):
        row["is_best"] = idx == 0

    best_row = comparison_rows[0]
    best_model_name = best_row["model_name"]
    best_kind = best_row["kind"]
    best_rmse = float(best_row["rmse"] or 0.0)
    best_val_pred = val_predictions[best_model_name]

    # Note if baseline beat ML models (honesty!)
    if best_kind == "baseline":
        warnings.append(
            f"The simple {best_model_name} outperformed more complex ML models on the chronological holdout. "
            "This often happens with short, noisy, or sparse datasets — selecting the simplest accurate model prevents overfitting."
        )

    # Check relative performance vs baseline
    baseline_row = next((r for r in comparison_rows if r["kind"] == "baseline"), None)
    beats_baseline = False
    if baseline_row and best_kind != "baseline":
        if baseline_row["wape"] is not None and best_row["wape"] is not None:
            beats_baseline = best_row["wape"] < baseline_row["wape"]
        else:
            beats_baseline = best_row["rmse"] < baseline_row["rmse"]

    # Refit BEST model on full historical series for future forecasting
    last_date = pd.to_datetime(ts["ds"].max())
    future_dates = pd.date_range(start=last_date + pd.tseries.frequencies.to_offset(pd_freq), periods=horizon_steps, freq=pd_freq).tolist()
    full_y = ts["y"].values.astype(float)

    final_model_obj: Any = None
    if best_kind == "baseline":
        future_preds = _baseline_predict(full_y, horizon_steps, seasonal_period=seasonal_period)
    elif best_kind == "timeseries":
        ets_full, _ = _fit_ets_model(full_y, seasonal_period=seasonal_period)
        future_preds = np.asarray(ets_full.forecast(horizon_steps), dtype=float)
        final_model_obj = ets_full
    else:
        estimator = candidate_defs[best_model_name]
        estimator.fit(supervised[feature_cols], supervised["y"].values.astype(float))
        future_preds = _recursive_ml_forecast(
            estimator,
            full_y.tolist(),
            future_dates,
            lags,
            windows,
            origin,
            feature_cols,
            freq=chosen_freq,
            allow_negative=allow_negative,
        )
        final_model_obj = estimator

    if not allow_negative:
        future_preds = np.maximum(0.0, future_preds)

    # Residual-based approximate 95% confidence band (widening slightly with horizon)
    horizon_scale = np.sqrt(1.0 + np.arange(horizon_steps) / max(horizon_steps, 1))
    band = 1.645 * best_rmse * horizon_scale  # ~90% practical interval
    lower = future_preds - band
    upper = future_preds + band
    if not allow_negative:
        lower = np.maximum(0.0, lower)

    forecast_df = pd.DataFrame(
        {
            "Date": future_dates,
            "Predicted_Sales": np.round(future_preds, 2),
            "Lower_Bound": np.round(lower, 2),
            "Upper_Bound": np.round(upper, 2),
        }
    )

    # Compute standardized business horizons: next day, next 7 days, next 30 days, next calendar month
    if chosen_freq == "D":
        next_day_val = float(future_preds[0]) if len(future_preds) >= 1 else None
        next_7_days_val = float(np.sum(future_preds[:7])) if len(future_preds) >= 7 else float(np.sum(future_preds))
        next_30_days_val = float(np.sum(future_preds[:30])) if len(future_preds) >= 30 else float(np.sum(future_preds))
        # Next month estimate (30-day rolling projection or calendar month if available)
        next_month_start = (last_date + pd.offsets.MonthBegin(1)).normalize()
        next_month_end = next_month_start + pd.offsets.MonthEnd(0)
        nm_mask = (forecast_df["Date"] >= next_month_start) & (forecast_df["Date"] <= next_month_end)
        if nm_mask.sum() >= 20:
            next_month_val = float(forecast_df.loc[nm_mask, "Predicted_Sales"].sum())
            next_month_basis = f"Calendar {next_month_start.strftime('%B %Y')} (partial/full forecast)"
        else:
            next_month_val = next_30_days_val
            next_month_basis = "30-day forward projection"
    elif chosen_freq.startswith("W"):
        avg_daily = float(future_preds[0] / 7.0)
        next_day_val = avg_daily
        next_7_days_val = float(future_preds[0])
        next_30_days_val = float(np.sum(future_preds[:4]) + (future_preds[4] * (2.0 / 7.0) if len(future_preds) > 4 else 0.0))
        next_month_val = next_30_days_val
        next_month_basis = "Estimated from weekly forecasts (4.29 weeks)"
    else:
        avg_daily = float(future_preds[0] / 30.0)
        next_day_val = avg_daily
        next_7_days_val = avg_daily * 7.0
        next_30_days_val = float(future_preds[0])
        next_month_val = float(future_preds[0])
        next_month_basis = "Next monthly period forecast"

    # Build validation comparison dataframe for Actual vs Predicted plotting
    val_df = pd.DataFrame(
        {
            "Date": val_dates,
            "Actual": np.round(y_val, 2),
            "Predicted": np.round(best_val_pred, 2),
        }
    )

    # Save best model using Joblib
    saved_model_path = None
    if save_model and final_model_obj is not None:
        os.makedirs(MODELS_DIR, exist_ok=True)
        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = sanitize_filename(f"{dataset_label}_{target_col}")
        saved_model_path = os.path.join(MODELS_DIR, f"{slug}_{ts_tag}.joblib")
        try:
            artifact = {
                "model_name": best_model_name,
                "model_kind": best_kind,
                "model": final_model_obj,
                "frequency": chosen_freq,
                "lags": lags,
                "windows": windows,
                "feature_cols": feature_cols,
                "origin": origin.isoformat(),
                "metrics": best_row,
                "trained_at": ts_tag,
            }
            joblib.dump(artifact, saved_model_path)
            meta_path = saved_model_path.replace(".joblib", "_meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                meta_out = {k: v for k, v in artifact.items() if k != "model"}
                json.dump(meta_out, f, indent=2, default=str)
        except Exception as exc:
            warnings.append(f"Trained model could not be saved to disk: {exc}")
            saved_model_path = None

    # Accuracy & limitations explanation
    wape_val = best_row["wape"]
    if wape_val is None:
        reliability = "Unknown"
    elif wape_val <= 15:
        reliability = "Strong (low holdout error)"
    elif wape_val <= 30:
        reliability = "Moderate (useful directional guide)"
    else:
        reliability = "Low (high volatility or limited history)"

    limitations = [
        "Forecasts are statistical ESTIMATES based strictly on historical patterns — they are NOT guaranteed future sales.",
        "External factors such as price changes, marketing campaigns, holidays, competitor actions, or economic shifts are not modeled unless present in the data.",
        f"Chronological validation used the most recent {val_size} { 'days' if chosen_freq=='D' else ('weeks' if chosen_freq.startswith('W') else 'months') } as an unseen test period.",
        "Prediction intervals widen with forecast horizon to reflect compounding uncertainty.",
    ]

    return {
        "available": True,
        "target_col": target_col,
        "frequency": chosen_freq,
        "frequency_label": "Daily" if chosen_freq == "D" else ("Weekly" if chosen_freq.startswith("W") else "Monthly"),
        "gap_report": gap_report,
        "historical_ts": ts.rename(columns={"ds": "Date", "y": "Actual"}),
        "validation_df": val_df,
        "forecast_df": forecast_df,
        "model_comparison": pd.DataFrame(comparison_rows),
        "comparison_records": comparison_rows,
        "best_model_name": best_model_name,
        "best_model_kind": best_kind,
        "best_metrics": best_row,
        "beats_baseline": beats_baseline,
        "reliability": reliability,
        "horizons": {
            "next_day": round(next_day_val, 2) if next_day_val is not None else None,
            "next_7_days": round(next_7_days_val, 2) if next_7_days_val is not None else None,
            "next_30_days": round(next_30_days_val, 2) if next_30_days_val is not None else None,
            "next_month": round(next_month_val, 2) if next_month_val is not None else None,
            "next_month_basis": next_month_basis,
        },
        "saved_model_path": saved_model_path,
        "warnings": warnings,
        "limitations": limitations,
        "is_estimate": True,
    }


def forecast_top_products(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    top_n: int = 5,
    missing_date_policy: str = "leave_gaps",
    horizon_days: int = 30,
) -> Dict[str, Any]:
    """Generate product-wise 30-day sales forecasts for top products with sufficient history."""
    if not mapping.get("product") or not mapping.get("date"):
        return {
            "available": False,
            "reason": "Product-wise forecasting requires both Product and Date columns.",
            "results": pd.DataFrame(),
        }

    std = get_standardized_frame(df, mapping)
    std = std.dropna(subset=["product", "date", "revenue"])
    if std.empty:
        return {
            "available": False,
            "reason": "No valid product transaction records with dates and revenue.",
            "results": pd.DataFrame(),
        }

    top_products = (
        std.groupby("product")["revenue"].sum().sort_values(ascending=False).head(top_n).index.tolist()
    )

    rows = []
    skipped = []
    for prod in top_products:
        sub = std[std["product"] == prod]
        ts, _ = aggregate_time_series(sub, target_col="revenue", freq="W-MON", missing_date_policy=missing_date_policy)
        if len(ts) < 8:
            skipped.append(f"{prod} (only {len(ts)} weeks)")
            continue
        res = train_and_forecast_sales(
            df[df[mapping["product"]] == prod].copy(),
            mapping,
            missing_date_policy=missing_date_policy,
            freq="W-MON",
            horizon_days=horizon_days,
            save_model=False,
            dataset_label="product",
        )
        if res.get("available"):
            hist_recent = float(ts["y"].tail(4).sum())
            pred_30 = res["horizons"]["next_30_days"]
            change_pct = ((pred_30 - hist_recent) / hist_recent * 100.0) if (hist_recent > 0 and pred_30 is not None) else None
            rows.append(
                {
                    "Product": str(prod),
                    "Best_Model": res["best_model_name"],
                    "Holdout_WAPE_Pct": res["best_metrics"]["wape"],
                    "Recent_4W_Actual": round(hist_recent, 2),
                    "Predicted_Next_30D": round(pred_30, 2) if pred_30 is not None else None,
                    "Expected_Change_Pct": round(change_pct, 1) if change_pct is not None else None,
                    "Weeks_Used": len(ts),
                }
            )
        else:
            skipped.append(f"{prod} ({res.get('reason', 'insufficient data')[:40]})")

    if not rows:
        return {
            "available": False,
            "reason": "None of the top products had sufficient weekly historical depth (8+ weeks) to forecast reliably.",
            "skipped": skipped,
            "results": pd.DataFrame(),
        }

    return {
        "available": True,
        "results": pd.DataFrame(rows),
        "skipped": skipped,
    }
