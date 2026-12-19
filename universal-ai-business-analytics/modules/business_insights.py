"""Rule-based AI business insights generator, optional LLM narrative enhancer, and grounded chatbot."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from utils.validators import format_currency, format_percent


def _build_facts_snapshot(
    fin: Dict[str, Any],
    sales: Dict[str, Any],
    sales_fc: Optional[Dict[str, Any]] = None,
    profit_fc: Optional[Dict[str, Any]] = None,
    currency_symbol: str = "$",
) -> Dict[str, Any]:
    """Assemble strictly Python-computed numerical facts (no fabricated values)."""
    m = fin.get("metrics", {})
    snapshot: Dict[str, Any] = {
        "currency_symbol": currency_symbol,
        "actual_metrics": {
            "total_revenue": m.get("total_revenue", {}).get("value"),
            "total_orders": m.get("total_orders", {}).get("value"),
            "total_quantity": m.get("total_quantity", {}).get("value"),
            "total_cogs": m.get("total_cogs", {}).get("value"),
            "gross_profit": m.get("gross_profit", {}).get("value"),
            "gross_margin_pct": m.get("gross_margin_pct", {}).get("value"),
            "operating_expenses": m.get("operating_expenses", {}).get("value"),
            "operating_profit": m.get("operating_profit", {}).get("value"),
            "profit_margin_pct": m.get("profit_margin_pct", {}).get("value"),
            "aov": m.get("average_order_value", {}).get("value"),
            "highest_revenue_product": m.get("highest_revenue_product", {}).get("name"),
            "highest_revenue_product_value": m.get("highest_revenue_product", {}).get("value"),
            "best_selling_product": m.get("best_selling_product", {}).get("name"),
            "lowest_selling_product": m.get("lowest_selling_product", {}).get("name"),
            "loss_making_products_count": m.get("loss_making_products_count", {}).get("value"),
        },
        "sales_trends": sales.get("period_insights", {}) if sales and sales.get("available") else {},
        "trend_direction": sales.get("trend_direction") if sales else None,
        "peak_weekday": sales.get("peak_weekday") if sales else None,
        "peak_month": sales.get("peak_month") if sales else None,
        "top_20_pct_product_share": sales.get("top_20_pct_product_share") if sales else None,
    }
    if sales_fc and sales_fc.get("available"):
        snapshot["sales_forecast_estimate"] = {
            "model": sales_fc["best_model_name"],
            "wape_pct": sales_fc["best_metrics"].get("wape"),
            "horizons": sales_fc["horizons"],
        }
    if profit_fc and profit_fc.get("available"):
        snapshot["profit_forecast_estimate"] = {
            "horizon_days": profit_fc["horizon_days"],
            "expected_revenue": profit_fc["expected_revenue"],
            "expected_cogs": profit_fc["expected_cogs"],
            "expected_operating_expenses": profit_fc["expected_operating_expenses"],
            "expected_gross_profit": profit_fc["expected_gross_profit"],
            "expected_operating_profit": profit_fc["expected_operating_profit"],
            "estimated_margin_pct": profit_fc["estimated_profit_margin_pct"],
            "overall_risk": profit_fc["overall_risk"],
        }
    return snapshot


def generate_business_insights(
    fin: Dict[str, Any],
    sales: Dict[str, Any],
    sales_fc: Optional[Dict[str, Any]] = None,
    profit_fc: Optional[Dict[str, Any]] = None,
    quality_report: Optional[Dict[str, Any]] = None,
    currency_symbol: str = "$",
) -> Dict[str, Any]:
    """Generate actionable, strictly data-grounded business insights without requiring any LLM API key."""
    insights: List[Dict[str, str]] = []
    m = fin.get("metrics", {})

    rev = m.get("total_revenue", {}).get("value")
    cogs = m.get("total_cogs", {}).get("value")
    gp = m.get("gross_profit", {}).get("value")
    opex = m.get("operating_expenses", {}).get("value")
    op = m.get("operating_profit", {}).get("value")
    margin = m.get("profit_margin_pct", {}).get("value")
    margin_basis = m.get("profit_margin_pct", {}).get("basis", "Profit Margin")

    # 1. Profitability overview
    if op is not None:
        if op < 0:
            insights.append(
                {
                    "category": "Profitability Alert",
                    "priority": "High",
                    "title": "Business is Operating at a Loss",
                    "finding": f"Actual Operating Profit is {format_currency(op, currency_symbol)} (margin: {format_percent(margin)}).",
                    "recommendation": "Audit both top expense categories and loss-making products immediately. Evaluate pricing adjustments or cost renegotiation to restore positive operating margin.",
                }
            )
        elif margin is not None and margin < 10.0:
            insights.append(
                {
                    "category": "Profitability Alert",
                    "priority": "Medium",
                    "title": "Slim Operating Margin",
                    "finding": f"Operating Profit is {format_currency(op, currency_symbol)} ({format_percent(margin)} margin).",
                    "recommendation": "Focus growth on high-margin products/categories and trim discretionary overhead to build a safer cash cushion.",
                }
            )
        else:
            insights.append(
                {
                    "category": "Profitability",
                    "priority": "Opportunity",
                    "title": "Healthy Operating Profitability",
                    "finding": f"Operating Profit reached {format_currency(op, currency_symbol)} ({format_percent(margin)} {margin_basis}).",
                    "recommendation": "Reinvest surplus into top-performing channels, high-velocity inventory, or customer retention campaigns.",
                }
            )
    elif gp is not None:
        gm = m.get("gross_margin_pct", {}).get("value")
        insights.append(
            {
                "category": "Profitability",
                "priority": "Medium",
                "title": "Gross Profit Strong — Operating Expenses Missing",
                "finding": f"Gross Profit is {format_currency(gp, currency_symbol)} ({format_percent(gm)} Gross Margin), but Operating Expenses are not included.",
                "recommendation": "Upload operating expenses (rent, payroll, utilities, marketing) to evaluate true Operating Profit.",
            }
        )
    elif rev is not None:
        insights.append(
            {
                "category": "Data Completeness",
                "priority": "Medium",
                "title": "Profitability Cannot Be Verified Yet",
                "finding": f"Total Revenue is {format_currency(rev, currency_symbol)}, but Cost of Goods Sold (COGS) is missing.",
                "recommendation": "Add product cost / COGS data to unlock Gross Profit, Margin, and Loss-Making Product detection.",
            }
        )

    # 2. Top revenue & product focus
    hr = m.get("highest_revenue_product", {})
    if hr.get("name"):
        insights.append(
            {
                "category": "Product Strategy",
                "priority": "Opportunity",
                "title": f"Top Revenue Driver: {hr['name']}",
                "finding": f"'{hr['name']}' generated {format_currency(hr.get('value'), currency_symbol)} ({hr.get('share_pct', 0):.1f}% of total revenue).",
                "recommendation": "Protect stock availability, supplier pricing, and placement for this flagship product while testing upsell/bundle offers around it.",
            }
        )

    if sales and sales.get("top_20_pct_product_share") is not None:
        p_share = sales["top_20_pct_product_share"]
        if p_share >= 65:
            insights.append(
                {
                    "category": "Concentration Risk",
                    "priority": "Medium",
                    "title": f"High Revenue Concentration (Top 20% = {p_share:.1f}%)",
                    "finding": f"The top 20% of products drive {p_share:.1f}% of total sales revenue.",
                    "recommendation": "Diversify revenue by promoting mid-tier, high-margin items to reduce dependence on a narrow product set.",
                }
            )

    # 3. Loss-making products
    loss_df = fin.get("loss_making_products", pd.DataFrame())
    if loss_df is not None and not loss_df.empty:
        total_loss = float(loss_df["Gross_Profit"].sum())
        worst_names = ", ".join(f"{r['Product']} ({format_currency(r['Gross_Profit'], currency_symbol)})" for _, r in loss_df.head(3).iterrows())
        insights.append(
            {
                "category": "Loss-Making Products",
                "priority": "High",
                "title": f"{len(loss_df)} Product(s) Selling Below Direct Cost",
                "finding": f"Combined gross loss is {format_currency(total_loss, currency_symbol)}. Worst performers: {worst_names}.",
                "recommendation": "Review unit pricing, discount leakage, and supplier costs immediately. Discontinue or reprice persistently unprofitable SKUs.",
            }
        )

    # 4. Cost & Operating Expense ratio
    if rev and rev > 0 and cogs is not None:
        cogs_pct = (cogs / rev) * 100.0
        if cogs_pct >= 70:
            insights.append(
                {
                    "category": "Cost Optimization",
                    "priority": "High",
                    "title": f"High Direct Cost Ratio ({cogs_pct:.1f}% of Revenue)",
                    "finding": f"COGS totals {format_currency(cogs, currency_symbol)}, absorbing {cogs_pct:.1f}% of revenue.",
                    "recommendation": "Negotiate bulk supplier discounts, reduce waste/shrinkage, or introduce targeted price increases on inelastic items.",
                }
            )

    eb = fin.get("expense_breakdown", pd.DataFrame())
    if eb is not None and not eb.empty:
        top_exp = eb.iloc[0]
        exp_pct_rev = (float(top_exp["Amount"]) / rev * 100.0) if (rev and rev > 0) else None
        extra_txt = f" ({exp_pct_rev:.1f}% of revenue)" if exp_pct_rev is not None else ""
        insights.append(
            {
                "category": "Expense Management",
                "priority": "Medium",
                "title": f"Largest Operating Expense: {top_exp['Expense_Category']}",
                "finding": f"'{top_exp['Expense_Category']}' accounts for {format_currency(top_exp['Amount'], currency_symbol)} ({top_exp['Share_Pct']:.1f}% of OpEx{extra_txt}).",
                "recommendation": "Benchmark this category against prior quarters and evaluate vendor contracts, automation, or fixed-to-variable cost shifts.",
            }
        )
    elif rev and rev > 0 and opex is not None and (opex / rev) * 100.0 >= 30:
        insights.append(
            {
                "category": "Expense Management",
                "priority": "Medium",
                "title": f"Elevated Overhead Ratio ({(opex/rev)*100:.1f}% of Revenue)",
                "finding": f"Operating Expenses total {format_currency(opex, currency_symbol)} without category breakdown.",
                "recommendation": "Categorize operating expenses (rent, payroll, utilities, marketing) to pinpoint savings opportunities.",
            }
        )

    # 5. Weakest & strongest periods + trend
    if sales and sales.get("available"):
        pi = sales.get("period_insights", {})
        best_m = pi.get("best_month")
        worst_m = pi.get("worst_month")
        if best_m and worst_m:
            insights.append(
                {
                    "category": "Seasonal & Period Performance",
                    "priority": "Opportunity",
                    "title": f"Best Month: {best_m['period']} | Weakest Month: {worst_m['period']}",
                    "finding": f"Peak revenue occurred in {best_m['period']} ({format_currency(best_m['revenue'], currency_symbol)}) vs lowest in {worst_m['period']} ({format_currency(worst_m['revenue'], currency_symbol)}).",
                    "recommendation": "Run targeted promotions, bundles, or cost-flexing plans ahead of historically weak months; pre-stock inventory before peak months.",
                }
            )
        td = sales.get("trend_direction")
        slope = sales.get("trend_slope_pct_per_period")
        if td == "downward":
            insights.append(
                {
                    "category": "Sales Trend Alert",
                    "priority": "High",
                    "title": f"Declining Sales Trajectory ({slope:+.1f}% per period)",
                    "finding": "The overall trend slope across the analyzed timeline is downward.",
                    "recommendation": "Investigate possible causes: customer churn, lost SKUs, stockouts, reduced marketing spend, or regional weakness. Compare top vs declining categories.",
                }
            )
        elif td == "upward":
            insights.append(
                {
                    "category": "Sales Trend",
                    "priority": "Opportunity",
                    "title": f"Positive Growth Momentum ({slope:+.1f}% per period)",
                    "finding": "Sales exhibit an upward trend across the historical period.",
                    "recommendation": "Plan working capital, staffing, and supplier capacity ahead of projected demand growth.",
                }
            )
        if sales.get("peak_weekday"):
            insights.append(
                {
                    "category": "Operations Planning",
                    "priority": "Opportunity",
                    "title": f"Peak Selling Day: {sales['peak_weekday']}",
                    "finding": f"Average daily revenue peaks on {sales['peak_weekday']}.",
                    "recommendation": "Align staffing, fulfillment, and digital ad budgets with high-demand days to maximize conversion.",
                }
            )

    # 6. Forecast-based insight (strictly labeled as ESTIMATE)
    if sales_fc and sales_fc.get("available"):
        n30 = sales_fc["horizons"].get("next_30_days")
        wape = sales_fc["best_metrics"].get("wape")
        insights.append(
            {
                "category": "Forecast Estimate",
                "priority": "Opportunity",
                "title": f"Next 30-Day Sales Forecast: {format_currency(n30, currency_symbol)} (Estimate)",
                "finding": f"Generated by {sales_fc['best_model_name']} with holdout WAPE of {format_percent(wape)} ({sales_fc['reliability']}).",
                "recommendation": "Use this estimate for directional inventory and cash-flow planning while monitoring actual weekly pace against the forecast interval.",
            }
        )

    if profit_fc and profit_fc.get("available"):
        p_status = profit_fc["expected_status"]
        p_val = profit_fc["expected_operating_profit"] if profit_fc["expected_operating_profit"] is not None else profit_fc["expected_gross_profit"]
        insights.append(
            {
                "category": "Profit Risk Outlook",
                "priority": "High" if p_status == "Loss" or profit_fc["overall_risk"] in {"High", "Critical"} else "Opportunity",
                "title": f"Projected 30-Day {p_status}: {format_currency(p_val, currency_symbol)} (Estimate)",
                "finding": f"Financial risk indicator is '{profit_fc['overall_risk']}' (estimated margin: {format_percent(profit_fc['estimated_profit_margin_pct'])}).",
                "recommendation": "Revisit variable costs and sales targets proactively if actual margins trail this projection.",
            }
        )

    # 7. Data quality caveat
    if quality_report and quality_report.get("quality_score", 100) < 85:
        insights.append(
            {
                "category": "Data Quality Caveat",
                "priority": "Medium",
                "title": f"Data Quality Score: {quality_report['quality_score']}/100",
                "finding": f"Detected {len(quality_report.get('issues', []))} data quality notice(s) that may affect analytical precision.",
                "recommendation": "Review the Data Cleaning page to resolve invalid dates, missing values, or duplicate records before executive reporting.",
            }
        )

    # Optional LLM narrative enhancement (strictly grounded in JSON facts, graceful fallback)
    llm_summary = _optional_llm_narrative(
        _build_facts_snapshot(fin, sales, sales_fc, profit_fc, currency_symbol)
    )

    return {
        "insights": insights,
        "llm_narrative": llm_summary,
        "mode": "LLM-Enhanced + Rule-Based" if llm_summary else "Rule-Based (Offline, Zero Hallucination)",
        "facts_snapshot": _build_facts_snapshot(fin, sales, sales_fc, profit_fc, currency_symbol),
    }


def _optional_llm_narrative(facts: Dict[str, Any]) -> Optional[str]:
    """Use an OpenAI-compatible LLM ONLY if explicitly configured in environment variables."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
    if not api_key or provider in {"", "none"}:
        return None
    try:
        from openai import OpenAI  # type: ignore

        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            temperature=0.2,
            max_tokens=350,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a senior financial analyst. Summarize ONLY the numbers provided in the JSON facts. "
                        "NEVER invent, estimate, or alter any figure. Clearly label forecasts as estimates and actuals as actuals. "
                        "If a metric is null/missing, explicitly say it is unavailable."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Write a concise 4-bullet executive summary from these verified metrics:\n{json.dumps(facts, default=str)}",
                },
            ],
        )
        return resp.choices[0].message.content
    except Exception:
        return None


def answer_business_question(
    question: str,
    fin: Dict[str, Any],
    sales: Dict[str, Any],
    sales_fc: Optional[Dict[str, Any]] = None,
    profit_fc: Optional[Dict[str, Any]] = None,
    quality_report: Optional[Dict[str, Any]] = None,
    currency_symbol: str = "$",
) -> str:
    """Answer natural-language business questions strictly from the analyzed dataset.

    Clearly distinguishes Actual vs Estimated vs Predicted figures.
    """
    q = (question or "").strip().lower()
    if not q:
        return "Please enter a business question (e.g., *'What is my total revenue?'* or *'Predict my sales for the next 30 days.'*)."

    m = fin.get("metrics", {})
    rev = m.get("total_revenue", {}).get("value")
    rev_status = m.get("total_revenue", {}).get("status", "unavailable").upper()
    cogs = m.get("total_cogs", {}).get("value")
    gp = m.get("gross_profit", {}).get("value")
    opex = m.get("operating_expenses", {}).get("value")
    op = m.get("operating_profit", {}).get("value")
    margin = m.get("profit_margin_pct", {}).get("value")
    aov = m.get("average_order_value", {}).get("value")
    orders = m.get("total_orders", {}).get("value")
    qty = m.get("total_quantity", {}).get("value")

    responses: List[str] = []

    # Predict / Forecast intent
    if re.search(r"\b(predict|forecast|next 30|next month|next 7|tomorrow|future|projection)\b", q):
        if sales_fc and sales_fc.get("available"):
            hz = sales_fc["horizons"]
            wape = sales_fc["best_metrics"].get("wape")
            block = [
                f"**[PREDICTED / ESTIMATE]** Sales Forecast (Model: `{sales_fc['best_model_name']}`, Holdout WAPE: `{format_percent(wape)}`):",
                f"- **Next Day:** {format_currency(hz.get('next_day'), currency_symbol)}",
                f"- **Next 7 Days:** {format_currency(hz.get('next_7_days'), currency_symbol)}",
                f"- **Next 30 Days:** {format_currency(hz.get('next_30_days'), currency_symbol)}",
                f"- **Next Month ({hz.get('next_month_basis', 'est.')}):** {format_currency(hz.get('next_month'), currency_symbol)}",
                "_Note: Forecasts are statistical estimates based on historical data, not guaranteed results._",
            ]
            if profit_fc and profit_fc.get("available") and ("profit" in q or "loss" in q):
                pf_val = profit_fc["expected_operating_profit"] if profit_fc["expected_operating_profit"] is not None else profit_fc["expected_gross_profit"]
                block.append(
                    f"\n**[PREDICTED / ESTIMATE]** Profit Projection ({profit_fc['horizon_days']} days): "
                    f"**{format_currency(pf_val, currency_symbol)}** ({profit_fc['expected_status']}, risk: `{profit_fc['overall_risk']}`)."
                )
            elif "profit" in q or "loss" in q:
                block.append("\nProfit prediction is **unavailable** because Cost (COGS) data is missing. Only revenue can be forecasted.")
            responses.append("\n".join(block))
        else:
            reason = sales_fc.get("reason", "Sales prediction has not been run yet.") if sales_fc else "Please run **Sales Prediction** first (requires dated historical sales data)."
            responses.append(f"**Forecast Unavailable:** {reason}")

    # Loss / Profit check
    if re.search(r"\b(loss|losing|profit|profitable|margin|earnings|net income)\b", q) and not (
        responses and "Profit Projection" in responses[0]
    ):
        if op is not None:
            status_word = "making a **PROFIT**" if op >= 0 else "making a **LOSS**"
            responses.append(
                f"**[ACTUAL]** Based on the uploaded dataset, your company is {status_word}:\n"
                f"- **Total Revenue:** {format_currency(rev, currency_symbol)}\n"
                f"- **COGS:** {format_currency(cogs, currency_symbol)}\n"
                f"- **Gross Profit:** {format_currency(gp, currency_symbol)}\n"
                f"- **Operating Expenses:** {format_currency(opex, currency_symbol)}\n"
                f"- **Operating Profit:** {format_currency(op, currency_symbol)} (**{format_percent(margin)}** margin)\n"
                "_Note: Net Profit after tax/interest/depreciation is not calculated because those items are not in the dataset._"
            )
        elif gp is not None:
            gm = m.get("gross_margin_pct", {}).get("value")
            loss_df = fin.get("loss_making_products", pd.DataFrame())
            extra = f"\n- **Loss-Making Products (Revenue < COGS):** {len(loss_df)}" if not loss_df.empty else ""
            responses.append(
                f"**[ACTUAL — Gross Level Only]** Operating Expenses are missing, so Operating Profit cannot be computed.\n"
                f"- **Gross Profit:** {format_currency(gp, currency_symbol)} (**{format_percent(gm)}** Gross Margin){extra}"
            )
        else:
            responses.append(
                "**Profit / Loss Unavailable:** Your dataset does not include Cost of Goods Sold (COGS), "
                "so profit or loss cannot be calculated reliably."
            )

    # Loss-making products specifically
    if re.search(r"\b(loss.making|unprofitable|losing money product|bad product|worst product|lowest)\b", q):
        loss_df = fin.get("loss_making_products", pd.DataFrame())
        low_p = m.get("lowest_selling_product", {})
        if loss_df is not None and not loss_df.empty:
            items = "\n".join(
                f"- **{r['Product']}**: Revenue {format_currency(r['Revenue'], currency_symbol)} vs COGS {format_currency(r['COGS'], currency_symbol)} → Loss **{format_currency(r['Gross_Profit'], currency_symbol)}**"
                for _, r in loss_df.head(5).iterrows()
            )
            responses.append(f"**[ACTUAL] Loss-Making Products ({len(loss_df)} total):**\n{items}")
        elif low_p.get("name"):
            unit_lbl = "units" if low_p.get("metric_type") == "units" else "revenue"
            val_fmt = f"{low_p['value']:,.0f} units" if unit_lbl == "units" else format_currency(low_p.get("value"), currency_symbol)
            msg = f"**[ACTUAL] Lowest-Selling Product:** **{low_p['name']}** ({val_fmt})."
            if not fin.get("has_cost_data"):
                msg += " (Cost data unavailable — cannot check whether it is loss-making.)"
            responses.append(msg)

    # Revenue / Sales / Orders / AOV
    if re.search(r"\b(total revenue|revenue|total sales|how much did we sell|orders|aov|average order|quantity|units sold)\b", q):
        if rev is not None:
            parts = [
                f"**[{rev_status}]** Key Revenue Summary:",
                f"- **Total Revenue:** {format_currency(rev, currency_symbol)}",
            ]
            if orders is not None:
                parts.append(f"- **Total Orders:** {orders:,.0f} ({m['total_orders']['status'].upper()})")
            if qty is not None:
                parts.append(f"- **Total Quantity Sold:** {qty:,.0f} units")
            if aov is not None:
                parts.append(f"- **Average Order Value (AOV):** {format_currency(aov, currency_symbol)}")
            responses.append("\n".join(parts))
        else:
            responses.append("**Revenue Unavailable:** No Revenue column (or Quantity × Unit Price) is mapped, or mixed currencies blocked aggregation.")

    # Top / highest product
    if re.search(r"\b(highest|top|best.selling|best product|most popular|biggest)\b", q) and not re.search(r"\b(expense|cost|month|period|region|category)\b", q):
        hr = m.get("highest_revenue_product", {})
        bs = m.get("best_selling_product", {})
        if hr.get("name"):
            txt = f"**[ACTUAL]** Highest-Revenue Product is **{hr['name']}** with {format_currency(hr.get('value'), currency_symbol)} ({hr.get('share_pct', 0):.1f}% of revenue)."
            if bs.get("name") and bs.get("metric_type") == "units":
                txt += f"\nBest-Selling by Units Sold is **{bs['name']}** ({bs['value']:,.0f} units)."
            responses.append(txt)
        else:
            responses.append("**Product Ranking Unavailable:** No Product/Item column is mapped in the dataset.")

    # Expenses / Costs
    if re.search(r"\b(expense|expenses|spending|cost|cogs|overhead|highest expense)\b", q):
        eb = fin.get("expense_breakdown", pd.DataFrame())
        parts = []
        if cogs is not None:
            parts.append(f"- **COGS (Direct Costs):** {format_currency(cogs, currency_symbol)}")
        if opex is not None:
            parts.append(f"- **Operating Expenses:** {format_currency(opex, currency_symbol)}")
        if eb is not None and not eb.empty:
            top_items = "\n".join(
                f"  - {r['Expense_Category']}: {format_currency(r['Amount'], currency_symbol)} ({r['Share_Pct']:.1f}%)"
                for _, r in eb.head(5).iterrows()
            )
            parts.append(f"**Top Expense Categories:**\n{top_items}")
        if parts:
            responses.append("**[ACTUAL] Cost & Expense Summary:**\n" + "\n".join(parts))
        else:
            responses.append("**Expense Data Unavailable:** Neither COGS nor Operating Expenses are present in the uploaded dataset.")

    # Best / Worst month or period
    if re.search(r"\b(month|period|best month|worst month|season|trend|growth)\b", q) and "next month" not in q:
        if sales and sales.get("available"):
            pi = sales.get("period_insights", {})
            best_m = pi.get("best_month")
            worst_m = pi.get("worst_month")
            if best_m and worst_m:
                txt = (
                    f"**[ACTUAL] Period Performance:**\n"
                    f"- **Best Month:** {best_m['period']} ({format_currency(best_m['revenue'], currency_symbol)})\n"
                    f"- **Weakest Month:** {worst_m['period']} ({format_currency(worst_m['revenue'], currency_symbol)})\n"
                    f"- **Overall Trend:** `{sales.get('trend_direction', 'unknown').title()}`"
                )
                if sales.get("peak_weekday"):
                    txt += f"\n- **Peak Day of Week:** {sales['peak_weekday']}"
                responses.append(txt)
            elif pi.get("best_day"):
                responses.append(
                    f"**[ACTUAL] Daily Performance:** Best day was **{pi['best_day']['period']}** "
                    f"({format_currency(pi['best_day']['revenue'], currency_symbol)}); "
                    f"lowest day was **{pi['worst_day']['period']}** ({format_currency(pi['worst_day']['revenue'], currency_symbol)})."
                )
        else:
            responses.append("**Period Analysis Unavailable:** No valid Date column is mapped.")

    # Region / Category / Branch
    if re.search(r"\b(region|country|state|market|area)\b", q):
        rs = sales.get("region_sales", pd.DataFrame()) if sales else pd.DataFrame()
        if not rs.empty:
            top = "\n".join(f"- **{r['Region']}**: {format_currency(r['Revenue'], currency_symbol)} ({r['Share_Pct']:.1f}%)" for _, r in rs.head(5).iterrows())
            responses.append(f"**[ACTUAL] Top Regions:**\n{top}")
        else:
            responses.append("**Regional Data Unavailable:** No Region column is mapped.")

    if re.search(r"\b(category|department|segment)\b", q):
        cs = sales.get("category_sales", pd.DataFrame()) if sales else pd.DataFrame()
        if not cs.empty:
            top = "\n".join(f"- **{r['Category']}**: {format_currency(r['Revenue'], currency_symbol)} ({r['Share_Pct']:.1f}%)" for _, r in cs.head(5).iterrows())
            responses.append(f"**[ACTUAL] Top Categories:**\n{top}")
        else:
            responses.append("**Category Data Unavailable:** No Product Category column is mapped.")

    # Recommendations / Improve performance
    if re.search(r"\b(improve|recommend|advice|suggestion|how can i|grow|reduce cost|strategy)\b", q):
        ins = generate_business_insights(fin, sales, sales_fc, profit_fc, quality_report, currency_symbol)["insights"]
        high_items = [i for i in ins if i["priority"] == "High"][:2] + [i for i in ins if i["priority"] != "High"][:2]
        if high_items:
            bullets = "\n".join(f"- **{i['title']}** — {i['recommendation']}" for i in high_items[:4])
            responses.append(f"**Data-Backed Recommendations:**\n{bullets}")

    if not responses:
        return (
            "I couldn't match that question to an available metric directly. Try asking:\n"
            "- *What is my total revenue and average order value?*\n"
            "- *How much profit did my company generate? Am I making a loss?*\n"
            "- *Which product has the highest sales or is making a loss?*\n"
            "- *What are my highest expenses?*\n"
            "- *Which month performed best?*\n"
            "- *Predict my sales for the next 30 days.*\n"
            "- *How can I improve my business performance?*"
        )

    return "\n\n".join(responses)
