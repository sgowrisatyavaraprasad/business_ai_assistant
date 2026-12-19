"""Chronological time-series aggregation, missing-date handling, and leak-free feature engineering."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def aggregate_time_series(
    std_df: pd.DataFrame,
    target_col: str = "revenue",
    freq: str = "D",
    missing_date_policy: str = "leave_gaps",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Aggregate transaction rows chronologically into a regular or observed-only time series.

    Args:
        std_df: Standardized dataframe containing 'date' and `target_col`.
        target_col: Numeric column to aggregate (e.g., 'revenue', 'cogs', 'operating_expense').
        freq: 'D' (daily), 'W-MON' (weekly), or 'MS' (monthly).
        missing_date_policy:
            - 'leave_gaps' (default): keep only observed dates (never invent zero sales silently)
            - 'fill_zero': fill missing dates with 0 (only when user confirms zero sales occurred)
            - 'forward_fill': carry forward previous observed value
            - 'interpolate': linear interpolation between observed values
    """
    if "date" not in std_df.columns or target_col not in std_df.columns:
        return pd.DataFrame(columns=["ds", "y"]), {"error": f"Required columns 'date' and '{target_col}' missing."}

    valid = std_df.dropna(subset=["date", target_col]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["ds", "y"]), {"error": f"No valid dated records found for '{target_col}'."}

    valid["date"] = pd.to_datetime(valid["date"], errors="coerce")
    valid = valid.dropna(subset=["date"]).sort_values("date")

    if freq == "D":
        valid["ds"] = valid["date"].dt.normalize()
        pd_freq = "D"
    elif freq in {"W", "W-MON"}:
        valid["ds"] = valid["date"].dt.to_period("W-MON").dt.start_time
        pd_freq = "W-MON"
    elif freq in {"M", "MS"}:
        valid["ds"] = valid["date"].dt.to_period("M").dt.to_timestamp()
        pd_freq = "MS"
    else:
        valid["ds"] = valid["date"].dt.normalize()
        pd_freq = "D"

    obs = valid.groupby("ds", as_index=False)[target_col].sum().rename(columns={target_col: "y"})
    obs = obs.sort_values("ds").reset_index(drop=True)

    full_idx = pd.date_range(start=obs["ds"].min(), end=obs["ds"].max(), freq=pd_freq)
    observed_count = len(obs)
    expected_count = len(full_idx)
    missing_count = max(0, expected_count - observed_count)
    missing_pct = round((missing_count / expected_count) * 100.0, 2) if expected_count else 0.0

    policy_used = missing_date_policy
    if missing_count > 0:
        if missing_date_policy == "fill_zero":
            ts = obs.set_index("ds").reindex(full_idx, fill_value=0.0).rename_axis("ds").reset_index()
        elif missing_date_policy == "forward_fill":
            ts = obs.set_index("ds").reindex(full_idx).ffill().rename_axis("ds").reset_index()
        elif missing_date_policy == "interpolate":
            ts = obs.set_index("ds").reindex(full_idx).interpolate(method="linear").rename_axis("ds").reset_index()
        else:
            ts = obs.copy()
            policy_used = "leave_gaps"
    else:
        ts = obs.copy()

    ts["y"] = ts["y"].astype(float)
    ts = ts.dropna(subset=["y"]).sort_values("ds").reset_index(drop=True)

    gap_report = {
        "frequency": pd_freq,
        "date_min": obs["ds"].min().strftime("%Y-%m-%d"),
        "date_max": obs["ds"].max().strftime("%Y-%m-%d"),
        "observed_periods": observed_count,
        "expected_periods": expected_count,
        "missing_periods": missing_count,
        "missing_pct": missing_pct,
        "missing_date_policy": policy_used,
        "final_series_length": len(ts),
    }
    return ts, gap_report


def get_lag_config(n_obs: int, freq: str = "D") -> Tuple[List[int], List[int]]:
    """Choose sensible lag & rolling window lengths that fit the available series length."""
    if freq == "D":
        lags = [l for l in (1, 7, 14, 30) if l < max(n_obs // 2, 2)]
        windows = [w for w in (7, 14, 30) if w < max(n_obs // 2, 2)]
    elif freq in {"W", "W-MON"}:
        lags = [l for l in (1, 2, 4, 8) if l < max(n_obs // 2, 2)]
        windows = [w for w in (4, 8) if w < max(n_obs // 2, 2)]
    else:
        lags = [l for l in (1, 2, 3, 6, 12) if l < max(n_obs // 2, 2)]
        windows = [w for w in (3, 6) if w < max(n_obs // 2, 2)]

    if not lags:
        lags = [1]
    if not windows:
        windows = [min(3, max(2, n_obs // 3))]
    return lags, windows


def add_date_features(df: pd.DataFrame, start_index_origin: Optional[pd.Timestamp] = None, freq: str = "D") -> pd.DataFrame:
    """Add deterministic calendar and cyclical features from 'ds'."""
    out = df.copy()
    ds = pd.to_datetime(out["ds"])
    out["month"] = ds.dt.month
    out["quarter"] = ds.dt.quarter
    out["year"] = ds.dt.year
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)

    if freq == "D":
        out["day_of_week"] = ds.dt.dayofweek
        out["day_of_month"] = ds.dt.day
        out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
        out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
        out["dom_sin"] = np.sin(2.0 * np.pi * out["day_of_month"] / 31.0)
        out["dom_cos"] = np.cos(2.0 * np.pi * out["day_of_month"] / 31.0)
    elif freq in {"W", "W-MON"}:
        out["week_of_year"] = ds.dt.isocalendar().week.astype(int)
        out["woy_sin"] = np.sin(2.0 * np.pi * out["week_of_year"] / 52.0)
        out["woy_cos"] = np.cos(2.0 * np.pi * out["week_of_year"] / 52.0)

    origin = start_index_origin if start_index_origin is not None else ds.min()
    out["time_idx"] = (ds - origin).dt.days.astype(float)
    return out


def build_supervised_features(
    ts_df: pd.DataFrame,
    freq: str = "D",
    lags: Optional[List[int]] = None,
    windows: Optional[List[int]] = None,
) -> Tuple[pd.DataFrame, List[str], List[int], List[int], pd.Timestamp]:
    """Create leak-free lag, shifted rolling-window, and calendar features.

    All lag & rolling features use strictly past values (shift >= 1).
    """
    df = ts_df[["ds", "y"]].sort_values("ds").reset_index(drop=True).copy()
    origin = pd.to_datetime(df["ds"].min())

    if lags is None or windows is None:
        auto_lags, auto_windows = get_lag_config(len(df), freq=freq)
        lags = lags if lags is not None else auto_lags
        windows = windows if windows is not None else auto_windows

    df = add_date_features(df, start_index_origin=origin, freq=freq)

    # Lag features (strictly past)
    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)

    # Shifted rolling features (computed on shift(1) so target y_t never leaks!)
    shifted = df["y"].shift(1)
    for win in windows:
        df[f"roll_mean_{win}"] = shifted.rolling(window=win, min_periods=max(1, win // 2)).mean()
        df[f"roll_std_{win}"] = shifted.rolling(window=win, min_periods=2).std().fillna(0.0)

    feature_cols = [c for c in df.columns if c not in {"ds", "y"}]
    supervised = df.dropna(subset=feature_cols).reset_index(drop=True)
    return supervised, feature_cols, lags, windows, origin


def build_single_future_row(
    target_date: pd.Timestamp,
    history_values: List[float],
    lags: List[int],
    windows: List[int],
    origin: pd.Timestamp,
    feature_cols: List[str],
    freq: str = "D",
) -> pd.DataFrame:
    """Build one feature row for recursive multi-step forecasting using past/predicted history only."""
    row_df = add_date_features(pd.DataFrame({"ds": [target_date]}), start_index_origin=origin, freq=freq)
    n = len(history_values)
    fallback_val = float(np.mean(history_values[-min(n, 7):])) if n > 0 else 0.0

    for lag in lags:
        val = history_values[-lag] if n >= lag else fallback_val
        row_df[f"lag_{lag}"] = float(val)

    for win in windows:
        slice_vals = history_values[-win:] if n > 0 else [fallback_val]
        row_df[f"roll_mean_{win}"] = float(np.mean(slice_vals))
        row_df[f"roll_std_{win}"] = float(np.std(slice_vals, ddof=1)) if len(slice_vals) >= 2 else 0.0

    for col in feature_cols:
        if col not in row_df.columns:
            row_df[col] = 0.0
    return row_df[feature_cols]
