"""Profit & loss forecasting module with strict separation of actual vs estimated results."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.data_mapper import get_standardized_frame
from modules.sales_predictor import train_and_forecast_sales
from utils.validators import safe_divide


def predict_profit_and_loss(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    cogs_is_unit_cost: bool = False,
    missing_date_policy: str = "leave_gaps",
    horizon_days: int = 30,
    external_expenses_df: Optional[pd.DataFrame] = None,
    external_expense_mapping: Optional[Dict[str, Optional[str]]] = None,
    sales_forecast_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Forecast future revenue, costs, operating expenses, and operating profit.

    Strictly refuses to fabricate profit predictions when cost data is missing.
    """
    std = get_standardized_frame(df, mapping, cogs_is_unit_cost=cogs_is_unit_cost)
    has_rev = bool(mapping.get("revenue")) or (bool(mapping.get("quantity")) and bool(mapping.get("unit_price")))
    has_cogs = bool(mapping.get("cogs")) and std["cogs"].notna().any()
    has_row_opex = bool(mapping.get("operating_expense")) and std["operating_expense"].notna().any()
    has_ext_opex = (
        external_expenses_df is not None
        and not external_expenses_df.empty
        and external_expense_mapping is not None
        and bool(external_expense_mapping.get("amount"))
    )
    has_date = bool(mapping.get("date")) and std["date"].notna().any()

    if not has_date or not has_rev:
        return {
            "available": False,
            "reason": "Profit & Loss prediction requires Date, Revenue, and Cost (COGS) historical data.",
            "can_forecast_revenue_only": has_date and has_rev,
        }

    # STRICT RULE: Never present sales predictions as profit predictions!
    if not has_cogs:
        return {
            "available": False,
            "reason": (
                "Profit prediction is UNAVAILABLE because Cost of Goods Sold (COGS) is missing from the dataset. "
                "We will NOT estimate profit from revenue alone. Please use Sales Prediction for revenue forecasts."
            ),
            "can_forecast_revenue_only": True,
        }

    # Forecast Revenue (reuse if already run with compatible settings)
    if sales_forecast_result and sales_forecast_result.get("available"):
        rev_fc = sales_forecast_result
    else:
        rev_fc = train_and_forecast_sales(
            df,
            mapping,
            missing_date_policy=missing_date_policy,
            horizon_days=horizon_days,
            save_model=False,
            target_col="revenue",
        )

    if not rev_fc.get("available"):
        return {
            "available": False,
            "reason": f"Revenue forecast failed: {rev_fc.get('reason', 'Insufficient history')}",
            "can_forecast_revenue_only": False,
        }

    expected_revenue = float(rev_fc["horizons"]["next_30_days"] or 0.0)
    fc_freq = rev_fc["frequency"]
    warnings: List[str] = list(rev_fc.get("warnings", []))

    # Forecast COGS directly if enough data, otherwise blend with historical COGS/Revenue ratio
    valid_rc = std.dropna(subset=["revenue", "cogs"])
    total_hist_rev = float(valid_rc["revenue"].sum())
    total_hist_cogs = float(valid_rc["cogs"].sum())
    hist_cogs_ratio = safe_divide(total_hist_cogs, total_hist_rev, 0.0) or 0.0

    cogs_fc_res = train_and_forecast_sales(
        df,
        mapping,
        missing_date_policy=missing_date_policy,
        freq=fc_freq,
        horizon_days=horizon_days,
        save_model=False,
        target_col="cogs",
    )

    if cogs_fc_res.get("available"):
        expected_cogs = float(cogs_fc_res["horizons"]["next_30_days"] or 0.0)
        cogs_method = f"Time-series model ({cogs_fc_res['best_model_name']})"
        cogs_df_series = cogs_fc_res["forecast_df"][["Date", "Predicted_Sales"]].rename(
            columns={"Predicted_Sales": "Predicted_COGS"}
        )
    else:
        expected_cogs = expected_revenue * hist_cogs_ratio
        cogs_method = f"Historical COGS-to-Revenue ratio ({hist_cogs_ratio*100:.1f}%)"
        warnings.append(f"COGS forecasted using historical ratio ({hist_cogs_ratio*100:.1f}%) due to limited direct cost history.")
        cogs_df_series = pd.DataFrame(
            {
                "Date": rev_fc["forecast_df"]["Date"],
                "Predicted_COGS": (rev_fc["forecast_df"]["Predicted_Sales"] * hist_cogs_ratio).round(2),
            }
        )

    # Forecast Operating Expenses (avoid double counting!)
    expected_opex: Optional[float] = None
    opex_method = "Unavailable"
    opex_included = False
    hist_monthly_opex = None

    if has_ext_opex and external_expenses_df is not None and external_expense_mapping is not None:
        amt_col = external_expense_mapping["amount"]
        date_col = external_expense_mapping.get("date")
        e_df = external_expenses_df.copy()
        e_df["_amt"] = pd.to_numeric(e_df[amt_col], errors="coerce").fillna(0.0)
        if date_col and date_col in e_df.columns:
            e_df["_date"] = pd.to_datetime(e_df[date_col], errors="coerce")
            e_m = e_df.dropna(subset=["_date"]).copy()
            e_m["Period"] = e_m["_date"].dt.to_period("M")
            m_totals = e_m.groupby("Period")["_amt"].sum()
            if not m_totals.empty:
                # Use weighted average favoring recent 3 months
                recent = m_totals.tail(3)
                hist_monthly_opex = float(recent.mean())
                expected_opex = hist_monthly_opex * (horizon_days / 30.0)
                opex_method = f"Recent {len(recent)}-month average from Expense Sheet"
                opex_included = True
        else:
            expected_opex = float(e_df["_amt"].sum())
            opex_method = "Total from undated Expense Sheet (approximate 30-day run rate)"
            warnings.append("External Expense Sheet lacks dates; Operating Expense projection is approximate.")
            opex_included = True
    elif has_row_opex:
        opex_fc_res = train_and_forecast_sales(
            df,
            mapping,
            missing_date_policy=missing_date_policy,
            freq=fc_freq,
            horizon_days=horizon_days,
            save_model=False,
            target_col="operating_expense",
        )
        if opex_fc_res.get("available"):
            expected_opex = float(opex_fc_res["horizons"]["next_30_days"] or 0.0)
            opex_method = f"Time-series model ({opex_fc_res['best_model_name']})"
            opex_included = True
        else:
            # Fallback to historical monthly average run rate
            valid_o = std.dropna(subset=["date", "operating_expense"]).copy()
            valid_o["Period"] = valid_o["date"].dt.to_period("M")
            m_totals = valid_o.groupby("Period")["operating_expense"].sum()
            if not m_totals.empty:
                recent = m_totals.tail(3)
                hist_monthly_opex = float(recent.mean())
                expected_opex = hist_monthly_opex * (horizon_days / 30.0)
                opex_method = f"Recent {len(recent)}-month average OpEx"
                opex_included = True

    expected_gross_profit = expected_revenue - expected_cogs
    expected_gross_margin = (safe_divide(expected_gross_profit, expected_revenue, 0.0) or 0.0) * 100.0

    if opex_included and expected_opex is not None:
        expected_operating_profit: Optional[float] = expected_gross_profit - expected_opex
        estimated_margin = (safe_divide(expected_operating_profit, expected_revenue, 0.0) or 0.0) * 100.0
        profit_basis = "Operating Profit (Revenue - COGS - Operating Expenses)"
        bottom_line = expected_operating_profit
    else:
        expected_operating_profit = None
        estimated_margin = expected_gross_margin
        profit_basis = "Gross Profit (Revenue - COGS; Operating Expenses unavailable)"
        bottom_line = expected_gross_profit
        warnings.append(
            "Operating Expenses are not available. Showing Projected GROSS Profit only — "
            "actual Operating Profit will be lower once rent, salaries, and overhead are deducted."
        )

    # Financial Risk Indicators
    risk_indicators: List[Dict[str, str]] = []
    risk_score = 0

    if bottom_line < 0:
        risk_score += 3
        risk_indicators.append(
            {
                "indicator": "Projected Loss Alert",
                "level": "Critical",
                "detail": f"Expected profit is negative ({bottom_line:,.2f}) over the next {horizon_days} days.",
            }
        )
    elif estimated_margin < 5.0:
        risk_score += 2
        risk_indicators.append(
            {
                "indicator": "Thin Profit Margin",
                "level": "High",
                "detail": f"Estimated margin is only {estimated_margin:.1f}%, leaving little buffer against cost spikes.",
            }
        )
    elif estimated_margin < 15.0:
        risk_score += 1
        risk_indicators.append(
            {
                "indicator": "Moderate Margin Buffer",
                "level": "Moderate",
                "detail": f"Estimated margin is {estimated_margin:.1f}%.",
            }
        )
    else:
        risk_indicators.append(
            {
                "indicator": "Healthy Margin Cushion",
                "level": "Low",
                "detail": f"Estimated margin is {estimated_margin:.1f}%.",
            }
        )

    rev_wape = rev_fc["best_metrics"].get("wape")
    if rev_wape is not None and rev_wape > 25:
        risk_score += 2
        risk_indicators.append(
            {
                "indicator": "High Revenue Volatility",
                "level": "High",
                "detail": f"Forecast holdout error (WAPE) is {rev_wape:.1f}%, indicating uncertain sales swings.",
            }
        )
    elif rev_wape is not None and rev_wape > 15:
        risk_score += 1
        risk_indicators.append(
            {
                "indicator": "Moderate Forecast Uncertainty",
                "level": "Moderate",
                "detail": f"Forecast holdout error (WAPE) is {rev_wape:.1f}%.",
            }
        )

    if hist_cogs_ratio > 0.75:
        risk_score += 1
        risk_indicators.append(
            {
                "indicator": "High Direct Cost Ratio",
                "level": "High",
                "detail": f"COGS consumes {hist_cogs_ratio*100:.1f}% of revenue historically.",
            }
        )

    overall_risk = (
        "Critical" if risk_score >= 4 else ("High" if risk_score >= 3 else ("Moderate" if risk_score >= 1 else "Low"))
    )

    # Combined projected schedule dataframe (Actual vs Estimated clearly tagged!)
    proj_df = rev_fc["forecast_df"][["Date", "Predicted_Sales"]].rename(columns={"Predicted_Sales": "Expected_Revenue"}).merge(
        cogs_df_series, on="Date", how="left"
    )
    proj_df["Predicted_COGS"] = proj_df["Predicted_COGS"].fillna(proj_df["Expected_Revenue"] * hist_cogs_ratio).round(2)
    proj_df["Expected_Gross_Profit"] = (proj_df["Expected_Revenue"] - proj_df["Predicted_COGS"]).round(2)
    n_steps = max(len(proj_df), 1)
    if opex_included and expected_opex is not None:
        # Allocate projected OpEx proportionally across forecast rows to match total
        per_step_opex = expected_opex / n_steps
        proj_df["Expected_OpEx"] = round(per_step_opex, 2)
        proj_df["Expected_Operating_Profit"] = (proj_df["Expected_Gross_Profit"] - proj_df["Expected_OpEx"]).round(2)
    proj_df["Data_Type"] = "Estimated Forecast"

    # Historical actual comparison (last 6 months if dated)
    hist_df = std.dropna(subset=["date", "revenue", "cogs"]).copy()
    hist_df["Period"] = hist_df["date"].dt.to_period("M").dt.to_timestamp()
    hist_agg = hist_df.groupby("Period", as_index=False).agg(Revenue=("revenue", "sum"), COGS=("cogs", "sum"))
    hist_agg["Gross_Profit"] = hist_agg["Revenue"] - hist_agg["COGS"]
    hist_agg["Data_Type"] = "Actual Historical"

    # Recent actual monthly benchmark
    actual_avg_monthly_rev = float(hist_agg["Revenue"].tail(3).mean()) if not hist_agg.empty else None
    actual_avg_monthly_gp = float(hist_agg["Gross_Profit"].tail(3).mean()) if not hist_agg.empty else None

    return {
        "available": True,
        "horizon_days": horizon_days,
        "profit_basis": profit_basis,
        "opex_included": opex_included,
        "expected_revenue": round(expected_revenue, 2),
        "expected_cogs": round(expected_cogs, 2),
        "expected_gross_profit": round(expected_gross_profit, 2),
        "expected_gross_margin_pct": round(expected_gross_margin, 2),
        "expected_operating_expenses": round(expected_opex, 2) if expected_opex is not None else None,
        "expected_operating_profit": round(expected_operating_profit, 2) if expected_operating_profit is not None else None,
        "estimated_profit_margin_pct": round(estimated_margin, 2),
        "expected_status": "Profit" if bottom_line >= 0 else "Loss",
        "expected_loss_amount": round(abs(bottom_line), 2) if bottom_line < 0 else 0.0,
        "expected_profit_amount": round(bottom_line, 2) if bottom_line >= 0 else 0.0,
        "cogs_method": cogs_method,
        "opex_method": opex_method,
        "overall_risk": overall_risk,
        "risk_indicators": risk_indicators,
        "projection_df": proj_df,
        "historical_monthly_df": hist_agg,
        "actual_avg_monthly_rev": round(actual_avg_monthly_rev, 2) if actual_avg_monthly_rev is not None else None,
        "actual_avg_monthly_gp": round(actual_avg_monthly_gp, 2) if actual_avg_monthly_gp is not None else None,
        "revenue_model_name": rev_fc["best_model_name"],
        "revenue_wape": rev_wape,
        "warnings": warnings,
        "is_estimate": True,
    }
