"""Financial analysis engine with strict accounting integrity and honest availability tracking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.data_mapper import get_standardized_frame
from utils.validators import detect_dataset_currencies, safe_divide


def _metric(value: Optional[float], status: str, note: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    item: Dict[str, Any] = {"value": value, "status": status, "note": note}
    if extra:
        item.update(extra)
    return item


def analyze_financials(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    options: Optional[Dict[str, Any]] = None,
    external_expenses_df: Optional[pd.DataFrame] = None,
    external_expense_mapping: Optional[Dict[str, Optional[str]]] = None,
) -> Dict[str, Any]:
    """Calculate financial KPIs strictly supported by the dataset.

    Options:
        - cogs_is_unit_cost (bool): multiply mapped COGS column by Quantity
        - revenue_includes_tax (bool): whether mapped revenue already includes tax (default True)
        - subtract_tax_for_net (bool): deduct tax from revenue when revenue includes tax (default False)
        - revenue_net_of_discount (bool): whether mapped revenue already reflects discounts (default True)
        - revenue_net_of_returns (bool): whether mapped revenue already reflects returns (default True)
        - allow_mixed_currency (bool): must remain False for financial integrity
    """
    opts = {
        "cogs_is_unit_cost": False,
        "revenue_includes_tax": True,
        "subtract_tax_for_net": False,
        "revenue_net_of_discount": True,
        "revenue_net_of_returns": True,
        "allow_mixed_currency": False,
    }
    if options:
        opts.update(options)

    std = get_standardized_frame(df, mapping, cogs_is_unit_cost=bool(opts["cogs_is_unit_cost"]))
    revenue_derived = bool(std["_revenue_derived"].any()) if "_revenue_derived" in std.columns else False

    mapped_cols = [c for c in mapping.values() if c and c in df.columns]
    currencies = detect_dataset_currencies(df, mapped_cols)
    multi_currency_blocked = len(currencies) > 1 and not opts["allow_mixed_currency"]

    warnings: List[str] = []
    if multi_currency_blocked:
        warnings.append(
            f"Multiple currencies detected ({', '.join(currencies)}). "
            "Aggregating mixed currencies without FX conversion would be inaccurate. "
            "Please filter or normalize the dataset to a single currency before relying on monetary totals."
        )

    has_revenue_col = bool(mapping.get("revenue")) or (bool(mapping.get("quantity")) and bool(mapping.get("unit_price")))
    has_qty = bool(mapping.get("quantity")) and std["quantity"].notna().any()
    has_cogs = bool(mapping.get("cogs")) and std["cogs"].notna().any()
    has_row_opex = bool(mapping.get("operating_expense")) and std["operating_expense"].notna().any()
    has_ext_opex = False

    # Prepare optional external operating expense table (e.g., separate Excel sheet)
    ext_opex_total = 0.0
    ext_opex_df = pd.DataFrame()
    if external_expenses_df is not None and not external_expenses_df.empty and external_expense_mapping:
        amt_col = external_expense_mapping.get("amount")
        if amt_col and amt_col in external_expenses_df.columns:
            e_copy = external_expenses_df.copy()
            e_copy["_amount"] = pd.to_numeric(e_copy[amt_col], errors="coerce").fillna(0.0)
            date_col = external_expense_mapping.get("date")
            if date_col and date_col in e_copy.columns:
                e_copy["_date"] = pd.to_datetime(e_copy[date_col], errors="coerce")
            else:
                e_copy["_date"] = pd.NaT
            cat_col = external_expense_mapping.get("category")
            if cat_col and cat_col in e_copy.columns:
                e_copy["_category"] = e_copy[cat_col].fillna("Uncategorized").astype(str).str.strip()
            else:
                e_copy["_category"] = "Operating Expense"
            ext_opex_total = float(e_copy["_amount"].sum())
            ext_opex_df = e_copy
            has_ext_opex = True

    if has_row_opex and has_ext_opex:
        warnings.append(
            "Both a row-level Operating Expense column and a separate Expense Sheet are loaded. "
            "To prevent double-counting, ONLY the separate Expense Sheet is used for Operating Expenses."
        )

    # Adjustments (discounts, taxes, returns) ONLY when confirmed
    raw_gross_sales = float(std["revenue"].sum(skipna=True)) if has_revenue_col else None
    total_discount = float(std["discount"].sum(skipna=True)) if mapping.get("discount") and std["discount"].notna().any() else None
    total_tax = float(std["tax"].sum(skipna=True)) if mapping.get("tax") and std["tax"].notna().any() else None
    total_returns = float(std["returns"].sum(skipna=True)) if mapping.get("returns") and std["returns"].notna().any() else None

    effective_revenue_series = std["revenue"].copy() if has_revenue_col else pd.Series(dtype=float)
    revenue_adjustments_note: List[str] = []

    if has_revenue_col:
        if mapping.get("discount") and not opts["revenue_net_of_discount"]:
            effective_revenue_series = effective_revenue_series - std["discount"].fillna(0.0)
            revenue_adjustments_note.append("deducted Discount")
        if mapping.get("returns") and not opts["revenue_net_of_returns"]:
            effective_revenue_series = effective_revenue_series - std["returns"].fillna(0.0)
            revenue_adjustments_note.append("deducted Returns")
        if mapping.get("tax") and opts["revenue_includes_tax"] and opts["subtract_tax_for_net"]:
            effective_revenue_series = effective_revenue_series - std["tax"].fillna(0.0)
            revenue_adjustments_note.append("excluded Tax")

    std["_effective_revenue"] = effective_revenue_series if has_revenue_col else np.nan
    total_revenue = float(effective_revenue_series.sum(skipna=True)) if has_revenue_col else None

    # Order count (prefer distinct order_id when available)
    if mapping.get("order_id") and std["order_id"].notna().any():
        order_count = int(std["order_id"].dropna().nunique())
        order_note = f"Distinct count of '{mapping['order_id']}'."
        order_status = "actual"
    else:
        if has_revenue_col:
            order_count = int(effective_revenue_series.notna().sum())
        else:
            order_count = int(len(df))
        order_note = "Row/transaction count (no Order ID column mapped)."
        order_status = "estimated" if has_revenue_col else "actual"

    # Total Quantity
    total_qty = float(std["quantity"].sum(skipna=True)) if has_qty else None

    # Total COGS
    total_cogs = float(std["cogs"].sum(skipna=True)) if has_cogs else None
    cogs_status = "estimated" if (has_cogs and opts["cogs_is_unit_cost"]) else ("actual" if has_cogs else "unavailable")

    # Operating Expenses (avoid double-counting!)
    if has_ext_opex:
        total_opex: Optional[float] = ext_opex_total
        opex_source = "external_sheet"
        opex_status = "actual"
    elif has_row_opex:
        total_opex = float(std["operating_expense"].sum(skipna=True))
        opex_source = "transaction_column"
        opex_status = "actual"
    else:
        total_opex = None
        opex_source = "none"
        opex_status = "unavailable"

    # Revenue / Sales metrics
    rev_status = "estimated" if revenue_derived else ("actual" if has_revenue_col else "unavailable")
    if multi_currency_blocked:
        rev_status = "unavailable"

    rev_note = (
        "Blocked due to mixed currencies without FX conversion."
        if multi_currency_blocked
        else (
            "Estimated from Quantity × Unit Selling Price."
            if revenue_derived
            else (
                "Net revenue (" + ", ".join(revenue_adjustments_note) + ")."
                if revenue_adjustments_note
                else f"Sum of mapped column '{mapping.get('revenue')}'."
                if has_revenue_col
                else "No Revenue or Quantity × Price columns mapped."
            )
        )
    )

    # Gross Profit = Revenue - COGS (only if COGS exists!)
    if not multi_currency_blocked and has_revenue_col and has_cogs:
        gross_profit: Optional[float] = total_revenue - total_cogs  # type: ignore[operator]
        gross_margin: Optional[float] = safe_divide(gross_profit, total_revenue)
        gross_margin_pct: Optional[float] = gross_margin * 100.0 if gross_margin is not None else None
        gp_status = "estimated" if (revenue_derived or opts["cogs_is_unit_cost"]) else "actual"
        gp_note = "Formula: Revenue - Cost of Goods Sold (COGS)."
    else:
        gross_profit = None
        gross_margin_pct = None
        gp_status = "unavailable"
        gp_note = (
            "Unavailable: Cost of Goods Sold (COGS) is not mapped. Profit cannot be calculated without cost data."
            if not has_cogs
            else "Unavailable: Revenue column missing or mixed currencies detected."
        )

    # Operating Profit = Gross Profit - Operating Expenses (ONLY when both COGS & OpEx exist)
    if not multi_currency_blocked and gross_profit is not None and total_opex is not None:
        operating_profit: Optional[float] = gross_profit - total_opex
        op_margin = safe_divide(operating_profit, total_revenue)
        profit_margin_pct: Optional[float] = op_margin * 100.0 if op_margin is not None else None
        op_status = "estimated" if (revenue_derived or opts["cogs_is_unit_cost"]) else "actual"
        op_note = f"Formula: Gross Profit - Operating Expenses (source: {opex_source.replace('_', ' ')})."
        margin_basis = "Operating Profit Margin"
    elif not multi_currency_blocked and gross_profit is not None and total_opex is None:
        operating_profit = None
        profit_margin_pct = gross_margin_pct
        op_status = "unavailable"
        op_note = "Unavailable: Operating Expenses are missing. Showing Gross Profit & Gross Margin only."
        margin_basis = "Gross Profit Margin (OpEx unavailable)"
    elif not multi_currency_blocked and has_revenue_col and not has_cogs and total_opex is not None:
        operating_profit = None
        profit_margin_pct = None
        op_status = "unavailable"
        op_note = (
            "Unavailable: COGS is missing. Operating Profit cannot be computed reliably from Operating Expenses alone "
            "without product/direct costs."
        )
        margin_basis = "Unavailable"
        warnings.append(
            "Operating Expenses were provided without COGS. We intentionally did NOT report "
            "(Revenue - Operating Expenses) as Net/Operating Profit to avoid overstating profitability."
        )
    else:
        operating_profit = None
        profit_margin_pct = None
        op_status = "unavailable"
        op_note = "Unavailable: Requires Revenue, COGS, and Operating Expenses."
        margin_basis = "Unavailable"

    # AOV = Total Revenue / Number of Orders
    aov = safe_divide(total_revenue, order_count) if (not multi_currency_blocked and has_revenue_col and order_count > 0) else None
    aov_status = "unavailable" if aov is None else ("estimated" if (revenue_derived or order_status == "estimated") else "actual")
    aov_note = (
        "Formula: Total Revenue / Number of Orders."
        if aov is not None
        else "Unavailable: Revenue or order count missing."
    )

    # Product-level financial analysis
    product_pnl = pd.DataFrame()
    best_selling_product = _metric(None, "unavailable", "Product column not mapped.")
    lowest_selling_product = _metric(None, "unavailable", "Product column not mapped.")
    highest_revenue_product = _metric(None, "unavailable", "Product column not mapped.")
    loss_making_products = pd.DataFrame()
    loss_products_status = "unavailable"
    loss_products_note = "Unavailable: Requires both Product and COGS columns."

    if mapping.get("product") and std["product"].notna().any() and has_revenue_col and not multi_currency_blocked:
        agg_dict: Dict[str, Any] = {"_effective_revenue": "sum"}
        if has_qty:
            agg_dict["quantity"] = "sum"
        if has_cogs:
            agg_dict["cogs"] = "sum"
        if mapping.get("order_id") and std["order_id"].notna().any():
            agg_dict["order_id"] = "nunique"

        grp = std.dropna(subset=["product"]).groupby("product", as_index=False).agg(agg_dict)
        grp = grp.rename(columns={"product": "Product", "_effective_revenue": "Revenue"})
        if "quantity" in grp.columns:
            grp = grp.rename(columns={"quantity": "Quantity"})
        if "cogs" in grp.columns:
            grp = grp.rename(columns={"cogs": "COGS"})
            grp["Gross_Profit"] = grp["Revenue"] - grp["COGS"]
            grp["Gross_Margin_Pct"] = grp.apply(
                lambda r: (safe_divide(r["Gross_Profit"], r["Revenue"], 0.0) or 0.0) * 100.0, axis=1
            )
            loss_making_products = grp[grp["Gross_Profit"] < 0].sort_values("Gross_Profit", ascending=True).reset_index(drop=True)
            loss_products_status = "actual" if not opts["cogs_is_unit_cost"] else "estimated"
            loss_products_note = (
                f"Identified {len(loss_making_products)} product(s) where Revenue < COGS."
                if len(loss_making_products) > 0
                else "No loss-making products detected (all products have Revenue >= COGS)."
            )
        if "order_id" in grp.columns:
            grp = grp.rename(columns={"order_id": "Orders"})
        total_rev_safe = total_revenue if total_revenue and total_revenue != 0 else 1.0
        grp["Revenue_Share_Pct"] = (grp["Revenue"] / total_rev_safe) * 100.0
        grp = grp.sort_values("Revenue", ascending=False).reset_index(drop=True)
        product_pnl = grp

        # Highest-Revenue Product
        top_rev = grp.iloc[0]
        highest_revenue_product = _metric(
            float(top_rev["Revenue"]),
            rev_status,
            f"Generated {top_rev['Revenue_Share_Pct']:.1f}% of total revenue.",
            extra={"name": str(top_rev["Product"]), "share_pct": float(top_rev["Revenue_Share_Pct"])},
        )

        # Best-Selling & Lowest-Selling Products (prefer Quantity, fallback to Revenue)
        if "Quantity" in grp.columns and grp["Quantity"].notna().any():
            qty_sorted = grp.sort_values("Quantity", ascending=False)
            best_q = qty_sorted.iloc[0]
            low_q = qty_sorted.iloc[-1]
            best_selling_product = _metric(
                float(best_q["Quantity"]),
                "actual",
                "Ranked by total units sold.",
                extra={"name": str(best_q["Product"]), "metric_type": "units"},
            )
            lowest_selling_product = _metric(
                float(low_q["Quantity"]),
                "actual",
                "Lowest units sold among active products.",
                extra={"name": str(low_q["Product"]), "metric_type": "units"},
            )
        else:
            best_r = grp.iloc[0]
            low_r = grp.iloc[-1]
            best_selling_product = _metric(
                float(best_r["Revenue"]),
                "estimated",
                "Ranked by revenue (Quantity column not mapped).",
                extra={"name": str(best_r["Product"]), "metric_type": "revenue"},
            )
            lowest_selling_product = _metric(
                float(low_r["Revenue"]),
                "estimated",
                "Ranked by revenue (Quantity column not mapped).",
                extra={"name": str(low_r["Product"]), "metric_type": "revenue"},
            )

    # Expense breakdown table
    expense_breakdown = pd.DataFrame()
    if has_ext_opex and not ext_opex_df.empty:
        eb = (
            ext_opex_df.groupby("_category", as_index=False)["_amount"]
            .sum()
            .rename(columns={"_category": "Expense_Category", "_amount": "Amount"})
            .sort_values("Amount", ascending=False)
            .reset_index(drop=True)
        )
        eb["Share_Pct"] = (eb["Amount"] / max(abs(eb["Amount"].sum()), 1e-9)) * 100.0
        expense_breakdown = eb
    elif has_row_opex and mapping.get("expense_category") and std["expense_category"].notna().any():
        eb = (
            std.dropna(subset=["expense_category"])
            .groupby("expense_category", as_index=False)["operating_expense"]
            .sum()
            .rename(columns={"expense_category": "Expense_Category", "operating_expense": "Amount"})
            .sort_values("Amount", ascending=False)
            .reset_index(drop=True)
        )
        eb["Share_Pct"] = (eb["Amount"] / max(abs(eb["Amount"].sum()), 1e-9)) * 100.0
        expense_breakdown = eb
    elif has_row_opex and mapping.get("category") and not has_ext_opex:
        # Only label as allocated category expenses carefully if no explicit expense_category
        pass

    # Period P&L table (monthly if date exists)
    monthly_pnl = pd.DataFrame()
    if mapping.get("date") and std["date"].notna().any() and has_revenue_col and not multi_currency_blocked:
        p_df = std.dropna(subset=["date"]).copy()
        p_df["Period"] = p_df["date"].dt.to_period("M").dt.to_timestamp()
        agg_m: Dict[str, Any] = {"_effective_revenue": "sum"}
        if has_cogs:
            agg_m["cogs"] = "sum"
        if has_row_opex and not has_ext_opex:
            agg_m["operating_expense"] = "sum"
        monthly_pnl = p_df.groupby("Period", as_index=False).agg(agg_m).rename(
            columns={"_effective_revenue": "Revenue", "cogs": "COGS", "operating_expense": "Operating_Expenses"}
        )

        # Merge external monthly expense sheet if available and dated
        if has_ext_opex and ext_opex_df["_date"].notna().any():
            ext_m = ext_opex_df.dropna(subset=["_date"]).copy()
            ext_m["Period"] = ext_m["_date"].dt.to_period("M").dt.to_timestamp()
            ext_grp = ext_m.groupby("Period", as_index=False)["_amount"].sum().rename(
                columns={"_amount": "Operating_Expenses"}
            )
            monthly_pnl = monthly_pnl.merge(ext_grp, on="Period", how="left")
            monthly_pnl["Operating_Expenses"] = monthly_pnl["Operating_Expenses"].fillna(0.0)

        if "COGS" in monthly_pnl.columns:
            monthly_pnl["Gross_Profit"] = monthly_pnl["Revenue"] - monthly_pnl["COGS"]
            if "Operating_Expenses" in monthly_pnl.columns:
                monthly_pnl["Operating_Profit"] = monthly_pnl["Gross_Profit"] - monthly_pnl["Operating_Expenses"]
                monthly_pnl["Profit_Margin_Pct"] = monthly_pnl.apply(
                    lambda r: (safe_divide(r["Operating_Profit"], r["Revenue"], 0.0) or 0.0) * 100.0, axis=1
                )
            else:
                monthly_pnl["Profit_Margin_Pct"] = monthly_pnl.apply(
                    lambda r: (safe_divide(r["Gross_Profit"], r["Revenue"], 0.0) or 0.0) * 100.0, axis=1
                )
        monthly_pnl = monthly_pnl.sort_values("Period").reset_index(drop=True)

    # Note: Do NOT fabricate net profit (interest, depreciation, income tax unknown)
    net_profit_note = (
        "Net Profit is NOT reported because non-operating items (interest, depreciation, corporate income tax) "
        "are not available in standard sales datasets. Operating Profit / Gross Profit are reported instead."
    )

    metrics = {
        "total_revenue": _metric(None if multi_currency_blocked else total_revenue, rev_status, rev_note),
        "total_sales": _metric(None if multi_currency_blocked else raw_gross_sales, rev_status, "Gross sales before optional post-mapping adjustments."),
        "total_orders": _metric(float(order_count), order_status, order_note),
        "total_quantity": _metric(total_qty, "actual" if has_qty else "unavailable", "Sum of mapped Quantity column." if has_qty else "Quantity column not mapped."),
        "total_cogs": _metric(None if multi_currency_blocked else total_cogs, "unavailable" if multi_currency_blocked else cogs_status, "Sum of direct product costs (COGS)." if has_cogs else "COGS column not mapped."),
        "gross_profit": _metric(gross_profit, gp_status, gp_note),
        "gross_margin_pct": _metric(gross_margin_pct, gp_status, "Gross Profit / Revenue × 100."),
        "operating_expenses": _metric(None if multi_currency_blocked else total_opex, "unavailable" if multi_currency_blocked else opex_status, f"Source: {opex_source.replace('_', ' ')}." if total_opex is not None else "No Operating Expense column or sheet mapped."),
        "operating_profit": _metric(operating_profit, op_status, op_note),
        "profit_margin_pct": _metric(profit_margin_pct, op_status if operating_profit is not None else gp_status, f"Basis: {margin_basis}.", extra={"basis": margin_basis}),
        "average_order_value": _metric(aov, aov_status, aov_note),
        "total_discount": _metric(None if multi_currency_blocked else total_discount, "actual" if total_discount is not None else "unavailable", "Sum of mapped Discount column."),
        "total_tax": _metric(None if multi_currency_blocked else total_tax, "actual" if total_tax is not None else "unavailable", "Sum of mapped Tax column."),
        "total_returns": _metric(None if multi_currency_blocked else total_returns, "actual" if total_returns is not None else "unavailable", "Sum of mapped Returns/Refunds column."),
        "best_selling_product": best_selling_product,
        "lowest_selling_product": lowest_selling_product,
        "highest_revenue_product": highest_revenue_product,
        "loss_making_products_count": _metric(
            float(len(loss_making_products)) if loss_products_status != "unavailable" else None,
            loss_products_status,
            loss_products_note,
        ),
        "net_profit": _metric(None, "unavailable", net_profit_note),
    }

    # Build concise summary table for exports/display
    summary_rows = [
        {"Metric": "Total Revenue", "Value": metrics["total_revenue"]["value"], "Status": metrics["total_revenue"]["status"], "Notes": metrics["total_revenue"]["note"]},
        {"Metric": "Total Sales (Unadjusted)", "Value": metrics["total_sales"]["value"], "Status": metrics["total_sales"]["status"], "Notes": metrics["total_sales"]["note"]},
        {"Metric": "Total Orders", "Value": metrics["total_orders"]["value"], "Status": metrics["total_orders"]["status"], "Notes": metrics["total_orders"]["note"]},
        {"Metric": "Total Quantity Sold", "Value": metrics["total_quantity"]["value"], "Status": metrics["total_quantity"]["status"], "Notes": metrics["total_quantity"]["note"]},
        {"Metric": "Total COGS", "Value": metrics["total_cogs"]["value"], "Status": metrics["total_cogs"]["status"], "Notes": metrics["total_cogs"]["note"]},
        {"Metric": "Gross Profit", "Value": metrics["gross_profit"]["value"], "Status": metrics["gross_profit"]["status"], "Notes": metrics["gross_profit"]["note"]},
        {"Metric": "Gross Margin (%)", "Value": metrics["gross_margin_pct"]["value"], "Status": metrics["gross_margin_pct"]["status"], "Notes": metrics["gross_margin_pct"]["note"]},
        {"Metric": "Operating Expenses", "Value": metrics["operating_expenses"]["value"], "Status": metrics["operating_expenses"]["status"], "Notes": metrics["operating_expenses"]["note"]},
        {"Metric": "Operating Profit", "Value": metrics["operating_profit"]["value"], "Status": metrics["operating_profit"]["status"], "Notes": metrics["operating_profit"]["note"]},
        {"Metric": "Profit Margin (%)", "Value": metrics["profit_margin_pct"]["value"], "Status": metrics["profit_margin_pct"]["status"], "Notes": metrics["profit_margin_pct"]["note"]},
        {"Metric": "Average Order Value (AOV)", "Value": metrics["average_order_value"]["value"], "Status": metrics["average_order_value"]["status"], "Notes": metrics["average_order_value"]["note"]},
        {"Metric": "Net Profit", "Value": None, "Status": "unavailable", "Notes": net_profit_note},
    ]

    return {
        "metrics": metrics,
        "summary_df": pd.DataFrame(summary_rows),
        "product_pnl": product_pnl,
        "loss_making_products": loss_making_products,
        "expense_breakdown": expense_breakdown,
        "monthly_pnl": monthly_pnl,
        "currencies": currencies,
        "multi_currency_blocked": multi_currency_blocked,
        "has_cost_data": bool(has_cogs),
        "has_opex_data": bool(has_row_opex or has_ext_opex),
        "opex_source": opex_source,
        "warnings": warnings,
        "net_profit_note": net_profit_note,
        "revenue_derived": revenue_derived,
        "is_profitable": (
            (operating_profit > 0)
            if operating_profit is not None
            else (gross_profit > 0 if gross_profit is not None else None)
        ),
    }
