"""Interactive Plotly visualization generator.

All charts strictly use real uploaded/analyzed data. If required columns are missing,
functions return (None, reason_message) so the dashboard hides unsupported charts cleanly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ChartResult = Tuple[Optional[go.Figure], Optional[str]]

# Cohesive corporate palette
PALETTE = {
    "primary": "#1E3A8A",     # Deep indigo-navy
    "secondary": "#0D9488",   # Teal
    "accent": "#3B82F6",      # Bright corporate blue
    "profit": "#059669",      # Emerald green
    "loss": "#DC2626",        # Crimson red
    "warning": "#D97706",     # Amber
    "expense": "#EA580C",     # Burnt orange
    "cogs": "#64748B",        # Slate gray
    "muted": "#94A3B8",
    "series": [
        "#1E3A8A", "#0D9488", "#3B82F6", "#D97706", "#7C3AED",
        "#059669", "#E11D48", "#0284C7", "#EA580C", "#64748B",
    ],
}


def _apply_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 390,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A", family="Inter, Segoe UI, sans-serif"), x=0.01),
        height=height,
        margin=dict(l=48, r=24, t=56, b=48),
        plot_bgcolor="rgba(248, 250, 252, 0.7)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#334155", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
        xaxis=dict(title=xaxis_title, showgrid=False, linecolor="#CBD5E1"),
        yaxis=dict(title=yaxis_title, gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
    )
    return fig


def chart_revenue_vs_expenses_profit(fin: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """1. Revenue vs Expenses vs Profit bar chart."""
    m = fin.get("metrics", {})
    rev = m.get("total_revenue", {}).get("value")
    if rev is None:
        return None, "Revenue data is unavailable (or blocked by mixed currencies)."

    labels = ["Total Revenue"]
    values = [rev]
    colors = [PALETTE["primary"]]

    cogs = m.get("total_cogs", {}).get("value")
    if cogs is not None:
        labels.append("COGS")
        values.append(cogs)
        colors.append(PALETTE["cogs"])

    gp = m.get("gross_profit", {}).get("value")
    if gp is not None:
        labels.append("Gross Profit")
        values.append(gp)
        colors.append(PALETTE["profit"] if gp >= 0 else PALETTE["loss"])

    opex = m.get("operating_expenses", {}).get("value")
    if opex is not None:
        labels.append("Operating Expenses")
        values.append(opex)
        colors.append(PALETTE["expense"])

    op = m.get("operating_profit", {}).get("value")
    if op is not None:
        labels.append("Operating Profit")
        values.append(op)
        colors.append(PALETTE["profit"] if op >= 0 else PALETTE["loss"])

    if len(labels) == 1:
        return None, "Only Revenue is available — upload Cost (COGS) and/or Operating Expense data to compare against Profit."

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[f"{currency_symbol}{v:,.0f}" for v in values],
                textposition="outside",
                hovertemplate=f"%{{x}}: {currency_symbol}%{{y:,.2f}}<extra></extra>",
            )
        ]
    )
    _apply_layout(fig, "Revenue vs Costs vs Profit", yaxis_title=f"Amount ({currency_symbol})", height=400)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(tickprefix=currency_symbol, automargin=True)
    return fig, None


def chart_monthly_sales_trend(sales: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """2. Monthly sales trend line chart."""
    df = sales.get("monthly_sales", pd.DataFrame())
    if df is None or df.empty or len(df) < 2:
        return None, "Requires a Date column spanning at least 2 distinct months to display a monthly trend."

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Period"],
            y=df["Revenue"],
            mode="lines+markers",
            name="Monthly Revenue",
            line=dict(color=PALETTE["primary"], width=3),
            marker=dict(size=7, color=PALETTE["accent"]),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.10)",
            hovertemplate=f"%{{x|%b %Y}}: {currency_symbol}%{{y:,.2f}}<extra>Revenue</extra>",
        )
    )
    if "Gross_Profit" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Period"],
                y=df["Gross_Profit"],
                mode="lines+markers",
                name="Gross Profit",
                line=dict(color=PALETTE["secondary"], width=2, dash="dash"),
                hovertemplate=f"%{{x|%b %Y}}: {currency_symbol}%{{y:,.2f}}<extra>Gross Profit</extra>",
            )
        )
    _apply_layout(fig, "Monthly Sales Trend", xaxis_title="Month", yaxis_title=f"Amount ({currency_symbol})")
    fig.update_yaxes(tickprefix=currency_symbol)
    return fig, None


def chart_daily_sales_trend(sales: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """3. Daily sales trend chart with 7-day moving average."""
    df = sales.get("daily_sales", pd.DataFrame())
    if df is None or df.empty or len(df) < 3:
        return None, "Requires at least 3 distinct dates to display a daily sales trend."

    plot_df = df.sort_values("Period").copy()
    plot_df["MA7"] = plot_df["Revenue"].rolling(window=7, min_periods=2).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["Period"],
            y=plot_df["Revenue"],
            mode="lines",
            name="Daily Sales",
            line=dict(color="rgba(59, 130, 246, 0.45)", width=1.5),
            hovertemplate=f"%{{x|%Y-%m-%d}}: {currency_symbol}%{{y:,.2f}}<extra>Daily Sales</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Period"],
            y=plot_df["MA7"],
            mode="lines",
            name="7-Period Moving Avg",
            line=dict(color=PALETTE["primary"], width=2.6),
            hovertemplate=f"%{{x|%Y-%m-%d}}: {currency_symbol}%{{y:,.2f}}<extra>7-Day Avg</extra>",
        )
    )
    _apply_layout(fig, "Daily Sales Trend", xaxis_title="Date", yaxis_title=f"Revenue ({currency_symbol})")
    fig.update_yaxes(tickprefix=currency_symbol)
    return fig, None


def chart_product_revenue_pie(fin: Dict[str, Any], currency_symbol: str = "$", top_n: int = 8) -> ChartResult:
    """4. Product-wise revenue donut/pie chart."""
    df = fin.get("product_pnl", pd.DataFrame())
    if df is None or df.empty:
        return None, "Requires a mapped Product/Item column and Revenue data."

    work = df.sort_values("Revenue", ascending=False).copy()
    if len(work) > top_n:
        top = work.head(top_n)[["Product", "Revenue"]].copy()
        other_sum = float(work.iloc[top_n:]["Revenue"].sum())
        if other_sum > 0:
            top = pd.concat([top, pd.DataFrame([{"Product": "Others", "Revenue": other_sum}])], ignore_index=True)
    else:
        top = work[["Product", "Revenue"]].copy()

    # Pie chart cannot display negative slices
    neg_count = int((top["Revenue"] < 0).sum())
    top = top[top["Revenue"] > 0]
    if top.empty:
        return None, "No positive product revenue values available for a pie chart."

    title = "Product-Wise Revenue Share" + (f" (Top {top_n})" if len(df) > top_n else "")
    fig = go.Figure(
        data=[
            go.Pie(
                labels=top["Product"],
                values=top["Revenue"],
                hole=0.45,
                marker=dict(colors=PALETTE["series"]),
                textinfo="percent+label",
                hovertemplate=f"<b>%{{label}}</b><br>Revenue: {currency_symbol}%{{value:,.2f}}<br>Share: %{{percent}}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title + (f" — {neg_count} negative SKU(s) excluded" if neg_count else ""), font=dict(size=16, color="#0F172A"), x=0.01),
        height=400,
        margin=dict(l=20, r=20, t=56, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="v", x=1.02, y=0.5),
    )
    return fig, None


def chart_expense_category_pie(fin: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """5. Expense category pie chart."""
    df = fin.get("expense_breakdown", pd.DataFrame())
    if df is None or df.empty:
        return None, "Expense category breakdown is unavailable. Upload categorized Operating Expenses (column or Excel expense sheet)."

    work = df[df["Amount"] > 0].copy()
    if work.empty:
        return None, "No positive expense amounts available to chart."

    fig = go.Figure(
        data=[
            go.Pie(
                labels=work["Expense_Category"],
                values=work["Amount"],
                hole=0.45,
                marker=dict(colors=["#EA580C", "#D97706", "#DC2626", "#7C3AED", "#1E3A8A", "#0D9488", "#64748B"]),
                textinfo="percent+label",
                hovertemplate=f"<b>%{{label}}</b><br>Expense: {currency_symbol}%{{value:,.2f}}<br>Share: %{{percent}}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Operating Expense Breakdown by Category", font=dict(size=16, color="#0F172A"), x=0.01),
        height=400,
        margin=dict(l=20, r=20, t=56, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="v", x=1.02, y=0.5),
    )
    return fig, None


def chart_actual_vs_predicted_sales(forecast_result: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """6. Actual vs Predicted Sales line chart with validation + future confidence band."""
    if not forecast_result or not forecast_result.get("available"):
        reason = forecast_result.get("reason", "Run Sales Prediction first to generate forecasts.") if forecast_result else "No sales prediction generated yet."
        return None, reason

    hist = forecast_result["historical_ts"].tail(90).copy()
    val = forecast_result.get("validation_df", pd.DataFrame())
    fc = forecast_result["forecast_df"].copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist["Date"],
            y=hist["Actual"],
            mode="lines",
            name="Actual Sales (Historical)",
            line=dict(color=PALETTE["primary"], width=2.2),
            hovertemplate=f"%{{x|%Y-%m-%d}}: {currency_symbol}%{{y:,.2f}}<extra>Actual</extra>",
        )
    )
    if val is not None and not val.empty:
        fig.add_trace(
            go.Scatter(
                x=val["Date"],
                y=val["Predicted"],
                mode="lines",
                name="Model Holdout Validation",
                line=dict(color=PALETTE["warning"], width=2, dash="dot"),
                hovertemplate=f"%{{x|%Y-%m-%d}}: {currency_symbol}%{{y:,.2f}}<extra>Validation Pred</extra>",
            )
        )

    # Confidence band
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc["Date"], fc["Date"].iloc[::-1]]),
            y=pd.concat([fc["Upper_Bound"], fc["Lower_Bound"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(13, 148, 136, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=True,
            name="Estimated ~90% Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc["Date"],
            y=fc["Predicted_Sales"],
            mode="lines+markers",
            name=f"Forecast ({forecast_result['best_model_name']})",
            line=dict(color=PALETTE["secondary"], width=2.8, dash="dash"),
            marker=dict(size=5),
            hovertemplate=f"%{{x|%Y-%m-%d}}: {currency_symbol}%{{y:,.2f}}<extra>Forecast (Est.)</extra>",
        )
    )

    _apply_layout(
        fig,
        f"Actual vs Predicted Sales ({forecast_result['frequency_label']} — Forecast Marked as Estimate)",
        xaxis_title="Date",
        yaxis_title=f"Sales ({currency_symbol})",
        height=430,
    )
    fig.update_yaxes(tickprefix=currency_symbol)
    return fig, None


def chart_profit_and_loss(fin: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """7. Profit & Loss chart by month (profit green, loss red)."""
    df = fin.get("monthly_pnl", pd.DataFrame())
    if df is None or df.empty:
        return None, "Monthly P&L chart requires Date, Revenue, and COGS columns."

    profit_col = "Operating_Profit" if "Operating_Profit" in df.columns else ("Gross_Profit" if "Gross_Profit" in df.columns else None)
    if profit_col is None:
        return None, "Cost (COGS) data is missing — cannot display Profit & Loss chart without cost information."

    label = "Operating Profit / Loss" if profit_col == "Operating_Profit" else "Gross Profit / Loss (OpEx unavailable)"
    colors = [PALETTE["profit"] if v >= 0 else PALETTE["loss"] for v in df[profit_col]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["Period"],
            y=df[profit_col],
            name=label,
            marker_color=colors,
            hovertemplate=f"%{{x|%b %Y}}: {currency_symbol}%{{y:,.2f}}<extra>{label}</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Period"],
            y=df["Revenue"],
            name="Revenue",
            mode="lines+markers",
            line=dict(color=PALETTE["primary"], width=2),
            hovertemplate=f"%{{x|%b %Y}}: {currency_symbol}%{{y:,.2f}}<extra>Revenue</extra>",
        )
    )
    _apply_layout(fig, f"Monthly {label}", xaxis_title="Month", yaxis_title=f"Amount ({currency_symbol})")
    fig.update_yaxes(tickprefix=currency_symbol)
    return fig, None


def chart_category_performance(sales: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """8. Category-wise performance bar chart."""
    df = sales.get("category_sales", pd.DataFrame())
    if df is None or df.empty:
        return None, "Requires a mapped Product Category column."

    top = df.head(12).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=top["Category"],
            y=top["Revenue"],
            name="Revenue",
            marker_color=PALETTE["primary"],
            hovertemplate=f"%{{x}}: {currency_symbol}%{{y:,.2f}}<extra>Revenue</extra>",
        )
    )
    if "Gross_Profit" in top.columns:
        fig.add_trace(
            go.Bar(
                x=top["Category"],
                y=top["Gross_Profit"],
                name="Gross Profit",
                marker_color=PALETTE["secondary"],
                hovertemplate=f"%{{x}}: {currency_symbol}%{{y:,.2f}}<extra>Gross Profit</extra>",
            )
        )
    _apply_layout(fig, "Category-Wise Performance", xaxis_title="Category", yaxis_title=f"Amount ({currency_symbol})")
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickprefix=currency_symbol)
    return fig, None


def chart_regional_sales(sales: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """9. Regional sales chart."""
    df = sales.get("region_sales", pd.DataFrame())
    if df is None or df.empty:
        return None, "Requires a mapped Region/Market/Country column."

    top = df.head(12).sort_values("Revenue", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                y=top["Region"],
                x=top["Revenue"],
                orientation="h",
                marker_color=PALETTE["accent"],
                text=[f"{currency_symbol}{v:,.0f} ({s:.1f}%)" for v, s in zip(top["Revenue"], top["Share_Pct"])],
                textposition="auto",
                hovertemplate=f"%{{y}}: {currency_symbol}%{{x:,.2f}}<extra>Region Revenue</extra>",
            )
        ]
    )
    _apply_layout(fig, "Regional Sales Performance", xaxis_title=f"Revenue ({currency_symbol})", yaxis_title="")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickprefix=currency_symbol)
    return fig, None


def chart_sales_growth(sales: Dict[str, Any]) -> ChartResult:
    """10. Sales growth % chart (monthly preferred, falls back to weekly/daily)."""
    ms = sales.get("monthly_sales", pd.DataFrame())
    ws = sales.get("weekly_sales", pd.DataFrame())
    ds = sales.get("daily_sales", pd.DataFrame())

    if ms is not None and len(ms) >= 3:
        df, title, fmt = ms.dropna(subset=["Growth_Pct"]), "Month-over-Month Sales Growth (%)", "%b %Y"
    elif ws is not None and len(ws) >= 4:
        df, title, fmt = ws.dropna(subset=["Growth_Pct"]), "Week-over-Week Sales Growth (%)", "%Y-%m-%d"
    elif ds is not None and len(ds) >= 4:
        df, title, fmt = ds.dropna(subset=["Growth_Pct"]).tail(30), "Day-over-Day Sales Growth (%, Last 30 Days)", "%Y-%m-%d"
    else:
        return None, "Insufficient dated periods to calculate period-over-period growth rates."

    if df.empty:
        return None, "No growth periods available."

    colors = [PALETTE["profit"] if v >= 0 else PALETTE["loss"] for v in df["Growth_Pct"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Period"],
                y=df["Growth_Pct"],
                marker_color=colors,
                text=[f"{v:+.1f}%" for v in df["Growth_Pct"]],
                textposition="outside",
                hovertemplate=f"%{{x|{fmt}}}: %{{y:+.2f}}%<extra>Growth</extra>",
            )
        ]
    )
    _apply_layout(fig, title, xaxis_title="Period", yaxis_title="Growth (%)")
    fig.update_yaxes(ticksuffix="%")
    return fig, None


def chart_branch_performance(sales: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """Bonus: Branch/Store sales comparison chart."""
    df = sales.get("branch_sales", pd.DataFrame())
    if df is None or df.empty:
        return None, "Requires a mapped Branch/Store column."

    top = df.head(12)
    fig = go.Figure(
        data=[
            go.Bar(
                x=top["Branch"],
                y=top["Revenue"],
                marker_color=PALETTE["secondary"],
                text=[f"{currency_symbol}{v:,.0f}" for v in top["Revenue"]],
                textposition="outside",
                hovertemplate=f"%{{x}}: {currency_symbol}%{{y:,.2f}}<extra>Branch Revenue</extra>",
            )
        ]
    )
    _apply_layout(fig, "Branch / Store Revenue Comparison", xaxis_title="Branch", yaxis_title=f"Revenue ({currency_symbol})")
    fig.update_yaxes(tickprefix=currency_symbol)
    return fig, None


def chart_model_comparison(forecast_result: Dict[str, Any]) -> ChartResult:
    """Bonus: Holdout WAPE comparison across baseline, ML, and ETS models."""
    comp = forecast_result.get("model_comparison", pd.DataFrame()) if forecast_result else pd.DataFrame()
    if comp is None or comp.empty or comp["wape"].isna().all():
        return None, "No model comparison metrics available yet."

    work = comp.dropna(subset=["wape"]).sort_values("wape", ascending=True)
    colors = [PALETTE["profit"] if b else PALETTE["accent"] for b in work["is_best"]]
    fig = go.Figure(
        data=[
            go.Bar(
                y=work["model_name"],
                x=work["wape"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:.2f}%" for v in work["wape"]],
                textposition="auto",
                hovertemplate="%{y}: WAPE %{x:.2f}%<extra>Lower is Better</extra>",
            )
        ]
    )
    _apply_layout(fig, "Model Validation Comparison — WAPE % (Lower is Better)", xaxis_title="WAPE (%)", yaxis_title="", height=320)
    fig.update_layout(hovermode="closest", yaxis=dict(autorange="reversed"))
    fig.update_xaxes(ticksuffix="%")
    return fig, None


def chart_profit_forecast_waterfall(profit_fc: Dict[str, Any], currency_symbol: str = "$") -> ChartResult:
    """Profit & Loss forecast bridge (Expected Revenue -> COGS -> OpEx -> Expected Profit)."""
    if not profit_fc or not profit_fc.get("available"):
        return None, profit_fc.get("reason", "Profit prediction unavailable.") if profit_fc else "Profit prediction unavailable."

    rev = profit_fc["expected_revenue"]
    cogs = profit_fc["expected_cogs"]
    opex = profit_fc.get("expected_operating_expenses")
    bottom = profit_fc["expected_operating_profit"] if profit_fc["expected_operating_profit"] is not None else profit_fc["expected_gross_profit"]

    x = ["Expected Revenue", "Projected COGS"]
    measure = ["absolute", "relative"]
    y = [rev, -cogs]
    text = [f"{currency_symbol}{rev:,.0f}", f"-{currency_symbol}{cogs:,.0f}"]

    if opex is not None:
        x.append("Projected OpEx")
        measure.append("relative")
        y.append(-opex)
        text.append(f"-{currency_symbol}{opex:,.0f}")
        x.append("Est. Operating Profit")
    else:
        x.append("Est. Gross Profit")

    measure.append("total")
    y.append(bottom)
    text.append(f"{currency_symbol}{bottom:,.0f}")

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measure,
            x=x,
            y=y,
            text=text,
            textposition="outside",
            increasing=dict(marker=dict(color=PALETTE["profit"])),
            decreasing=dict(marker=dict(color=PALETTE["expense"])),
            totals=dict(marker=dict(color=PALETTE["primary"] if bottom >= 0 else PALETTE["loss"])),
        )
    )
    _apply_layout(
        fig,
        f"Projected {profit_fc['horizon_days']}-Day P&L Bridge (ESTIMATE)",
        yaxis_title=f"Amount ({currency_symbol})",
        height=400,
    )
    fig.update_yaxes(tickprefix=currency_symbol)
    fig.update_layout(hovermode="closest")
    return fig, None
