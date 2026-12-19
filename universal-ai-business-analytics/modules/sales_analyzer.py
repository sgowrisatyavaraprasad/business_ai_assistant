"""Sales analysis engine: multi-granularity time series, dimensional breakdowns, growth & seasonality."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.data_mapper import get_standardized_frame
from utils.validators import safe_divide


def _dimension_breakdown(
    df: pd.DataFrame,
    group_col: str,
    label: str,
    has_qty: bool,
    has_cogs: bool,
) -> pd.DataFrame:
    if group_col not in df.columns or not df[group_col].notna().any():
        return pd.DataFrame()
    agg: Dict[str, Any] = {"revenue": "sum"}
    if has_qty:
        agg["quantity"] = "sum"
    if has_cogs:
        agg["cogs"] = "sum"
    if "order_id" in df.columns and df["order_id"].notna().any():
        agg["order_id"] = "nunique"
    else:
        agg["_row"] = "count"

    grp = df.dropna(subset=[group_col]).groupby(group_col, as_index=False).agg(agg)
    rename_map = {
        group_col: label,
        "revenue": "Revenue",
        "quantity": "Quantity",
        "cogs": "COGS",
        "order_id": "Orders",
        "_row": "Orders",
    }
    grp = grp.rename(columns={k: v for k, v in rename_map.items() if k in grp.columns})
    total_rev = float(grp["Revenue"].sum())
    grp["Share_Pct"] = grp["Revenue"].apply(lambda x: (safe_divide(x, total_rev, 0.0) or 0.0) * 100.0)
    if "COGS" in grp.columns:
        grp["Gross_Profit"] = grp["Revenue"] - grp["COGS"]
        grp["Gross_Margin_Pct"] = grp.apply(
            lambda r: (safe_divide(r["Gross_Profit"], r["Revenue"], 0.0) or 0.0) * 100.0, axis=1
        )
    return grp.sort_values("Revenue", ascending=False).reset_index(drop=True)


def _aggregate_period(df: pd.DataFrame, rule: str, has_qty: bool, has_cogs: bool) -> pd.DataFrame:
    """Aggregate dated records by pandas resample rule ('D', 'W-MON', 'MS', 'YS')."""
    if df.empty:
        return pd.DataFrame()
    tmp = df.set_index("date").sort_index()
    agg: Dict[str, Any] = {"revenue": "sum", "_row": "count"}
    if has_qty:
        agg["quantity"] = "sum"
    if has_cogs:
        agg["cogs"] = "sum"

    res = tmp.resample(rule).agg(agg).reset_index().rename(
        columns={"date": "Period", "revenue": "Revenue", "_row": "Transactions", "quantity": "Quantity", "cogs": "COGS"}
    )
    # Keep only periods that actually had transactions (avoid inventing zeros for missing periods)
    res = res[res["Transactions"] > 0].copy().reset_index(drop=True)
    res["Growth_Pct"] = res["Revenue"].pct_change().replace([np.inf, -np.inf], np.nan) * 100.0
    if "COGS" in res.columns:
        res["Gross_Profit"] = res["Revenue"] - res["COGS"]
    return res


def analyze_sales(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    cogs_is_unit_cost: bool = False,
) -> Dict[str, Any]:
    """Perform comprehensive multi-granularity and multi-dimensional sales analysis."""
    std = get_standardized_frame(df, mapping, cogs_is_unit_cost=cogs_is_unit_cost)
    std["_row"] = 1

    has_revenue = bool(mapping.get("revenue")) or (bool(mapping.get("quantity")) and bool(mapping.get("unit_price")))
    has_date = bool(mapping.get("date")) and std["date"].notna().any()
    has_qty = bool(mapping.get("quantity")) and std["quantity"].notna().any()
    has_cogs = bool(mapping.get("cogs")) and std["cogs"].notna().any()

    if not has_revenue:
        return {
            "available": False,
            "reason": "Revenue (or Quantity + Unit Selling Price) column is required for sales analysis.",
            "available_granularities": [],
        }

    dated = std.dropna(subset=["date"]).sort_values("date").copy() if has_date else pd.DataFrame()
    date_span_days = 0
    date_min = None
    date_max = None
    daily_sales = pd.DataFrame()
    weekly_sales = pd.DataFrame()
    monthly_sales = pd.DataFrame()
    yearly_sales = pd.DataFrame()
    available_granularities: List[str] = []

    if has_date and not dated.empty:
        date_min = dated["date"].min()
        date_max = dated["date"].max()
        date_span_days = int((date_max - date_min).days) + 1

        daily_sales = _aggregate_period(dated, "D", has_qty, has_cogs)
        if len(daily_sales) >= 2:
            available_granularities.append("Daily")

        if date_span_days >= 14:
            weekly_sales = _aggregate_period(dated, "W-MON", has_qty, has_cogs)
            if len(weekly_sales) >= 2:
                available_granularities.append("Weekly")

        if date_span_days >= 35:
            monthly_sales = _aggregate_period(dated, "MS", has_qty, has_cogs)
            if len(monthly_sales) >= 2:
                available_granularities.append("Monthly")
        else:
            monthly_sales = _aggregate_period(dated, "MS", has_qty, has_cogs)

        if date_span_days >= 365:
            yearly_sales = _aggregate_period(dated, "YS", has_qty, has_cogs)
            if len(yearly_sales) >= 2:
                available_granularities.append("Yearly")
        else:
            yearly_sales = _aggregate_period(dated, "YS", has_qty, has_cogs)

    # Best / recommended default granularity
    if "Monthly" in available_granularities and len(monthly_sales) >= 6:
        default_granularity = "Monthly"
        primary_ts = monthly_sales
    elif "Weekly" in available_granularities and len(weekly_sales) >= 6:
        default_granularity = "Weekly"
        primary_ts = weekly_sales
    elif not daily_sales.empty:
        default_granularity = "Daily"
        primary_ts = daily_sales
    else:
        default_granularity = "None"
        primary_ts = pd.DataFrame()

    # Period insights (highest, lowest, trend, growth/decline)
    period_insights: Dict[str, Any] = {}
    if not monthly_sales.empty:
        best_m = monthly_sales.loc[monthly_sales["Revenue"].idxmax()]
        worst_m = monthly_sales.loc[monthly_sales["Revenue"].idxmin()]
        period_insights["best_month"] = {
            "period": best_m["Period"].strftime("%Y-%m"),
            "revenue": float(best_m["Revenue"]),
        }
        period_insights["worst_month"] = {
            "period": worst_m["Period"].strftime("%Y-%m"),
            "revenue": float(worst_m["Revenue"]),
        }
        if len(monthly_sales) >= 2:
            last_g = monthly_sales["Growth_Pct"].iloc[-1]
            avg_g = monthly_sales["Growth_Pct"].dropna().mean()
            period_insights["latest_mom_growth_pct"] = None if pd.isna(last_g) else float(last_g)
            period_insights["avg_mom_growth_pct"] = None if pd.isna(avg_g) else float(avg_g)
            period_insights["positive_growth_months"] = int((monthly_sales["Growth_Pct"].dropna() > 0).sum())
            period_insights["negative_growth_months"] = int((monthly_sales["Growth_Pct"].dropna() < 0).sum())

    if not daily_sales.empty:
        best_d = daily_sales.loc[daily_sales["Revenue"].idxmax()]
        worst_d = daily_sales.loc[daily_sales["Revenue"].idxmin()]
        period_insights["best_day"] = {
            "period": best_d["Period"].strftime("%Y-%m-%d"),
            "revenue": float(best_d["Revenue"]),
        }
        period_insights["worst_day"] = {
            "period": worst_d["Period"].strftime("%Y-%m-%d"),
            "revenue": float(worst_d["Revenue"]),
        }

    # Trend slope on primary time series
    trend_direction = "insufficient_data"
    trend_slope_pct = None
    if len(primary_ts) >= 4:
        y = primary_ts["Revenue"].values.astype(float)
        x = np.arange(len(y), dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
        mean_y = float(np.mean(y))
        rel = (slope / mean_y) * 100.0 if mean_y > 0 else 0.0
        trend_slope_pct = round(rel, 2)
        if rel > 1.5:
            trend_direction = "upward"
        elif rel < -1.5:
            trend_direction = "downward"
        else:
            trend_direction = "stable"

    # Seasonality patterns (weekday & calendar month)
    weekday_seasonality = pd.DataFrame()
    month_seasonality = pd.DataFrame()
    peak_weekday = None
    peak_month = None
    if not daily_sales.empty and len(daily_sales) >= 14:
        ds = daily_sales.copy()
        ds["Weekday_Num"] = ds["Period"].dt.dayofweek
        ds["Weekday"] = ds["Period"].dt.day_name()
        weekday_seasonality = (
            ds.groupby(["Weekday_Num", "Weekday"], as_index=False)["Revenue"]
            .mean()
            .sort_values("Weekday_Num")
            .rename(columns={"Revenue": "Avg_Daily_Revenue"})
            .reset_index(drop=True)
        )
        peak_weekday = str(weekday_seasonality.loc[weekday_seasonality["Avg_Daily_Revenue"].idxmax(), "Weekday"])

    if not monthly_sales.empty and len(monthly_sales) >= 6:
        ms = monthly_sales.copy()
        ms["Month_Num"] = ms["Period"].dt.month
        ms["Month"] = ms["Period"].dt.strftime("%b")
        month_seasonality = (
            ms.groupby(["Month_Num", "Month"], as_index=False)["Revenue"]
            .mean()
            .sort_values("Month_Num")
            .rename(columns={"Revenue": "Avg_Monthly_Revenue"})
            .reset_index(drop=True)
        )
        peak_month = str(month_seasonality.loc[month_seasonality["Avg_Monthly_Revenue"].idxmax(), "Month"])

    # Optional statsmodels seasonal decomposition when >= 24 monthly or >= 28 daily points
    decomposition_info: Optional[Dict[str, Any]] = None
    if len(monthly_sales) >= 24:
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose

            s = monthly_sales.set_index("Period")["Revenue"].asfreq("MS").interpolate()
            dec = seasonal_decompose(s, model="additive", period=12, extrapolate_trend="freq")
            decomposition_info = {
                "frequency": "Monthly (period=12)",
                "seasonal_strength": float(np.std(dec.seasonal) / max(np.std(dec.resid + dec.seasonal), 1e-9)),
            }
        except Exception:
            decomposition_info = None
    elif len(daily_sales) >= 28:
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose

            s = daily_sales.set_index("Period")["Revenue"].asfreq("D").interpolate()
            if s.notna().sum() >= 28:
                dec = seasonal_decompose(s, model="additive", period=7, extrapolate_trend="freq")
                decomposition_info = {
                    "frequency": "Daily (weekly period=7)",
                    "seasonal_strength": float(np.std(dec.seasonal) / max(np.std(dec.resid + dec.seasonal), 1e-9)),
                }
        except Exception:
            decomposition_info = None

    # Dimensional breakdowns
    product_sales = _dimension_breakdown(std, "product", "Product", has_qty, has_cogs) if mapping.get("product") else pd.DataFrame()
    category_sales = _dimension_breakdown(std, "category", "Category", has_qty, has_cogs) if mapping.get("category") else pd.DataFrame()
    region_sales = _dimension_breakdown(std, "region", "Region", has_qty, has_cogs) if mapping.get("region") else pd.DataFrame()
    branch_sales = _dimension_breakdown(std, "branch", "Branch", has_qty, has_cogs) if mapping.get("branch") else pd.DataFrame()
    customer_sales = _dimension_breakdown(std, "customer", "Customer", has_qty, has_cogs) if mapping.get("customer") else pd.DataFrame()

    # Pareto concentration (top 20% products share)
    top_20_pct_share = None
    if not product_sales.empty and len(product_sales) >= 5:
        n_top = max(1, int(np.ceil(len(product_sales) * 0.2)))
        top_20_pct_share = float(product_sales.head(n_top)["Share_Pct"].sum())

    return {
        "available": True,
        "date_range": (date_min.strftime("%Y-%m-%d"), date_max.strftime("%Y-%m-%d")) if (date_min and date_max) else None,
        "date_span_days": date_span_days,
        "available_granularities": available_granularities,
        "default_granularity": default_granularity,
        "daily_sales": daily_sales,
        "weekly_sales": weekly_sales,
        "monthly_sales": monthly_sales,
        "yearly_sales": yearly_sales,
        "product_sales": product_sales,
        "category_sales": category_sales,
        "region_sales": region_sales,
        "branch_sales": branch_sales,
        "customer_sales": customer_sales,
        "weekday_seasonality": weekday_seasonality,
        "month_seasonality": month_seasonality,
        "peak_weekday": peak_weekday,
        "peak_month": peak_month,
        "trend_direction": trend_direction,
        "trend_slope_pct_per_period": trend_slope_pct,
        "period_insights": period_insights,
        "decomposition_info": decomposition_info,
        "top_20_pct_product_share": top_20_pct_share,
    }
