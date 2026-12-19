"""Automatic column detection, ambiguity flagging, and manual mapping module."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from utils.validators import parse_date_series, parse_numeric_series

# Canonical business schema fields
CANONICAL_FIELDS: Dict[str, Dict[str, Any]] = {
    "date": {
        "label": "Date / Transaction Date",
        "kind": "date",
        "description": "Transaction, order, or invoice date used for trends and forecasting.",
        "exact_aliases": [
            "date", "order_date", "transaction_date", "sales_date", "invoice_date",
            "trans_date", "bill_date", "purchase_date", "sale_date", "timestamp",
            "period", "month", "order_datetime", "txn_date", "booking_date",
        ],
        "keywords": ["date", "day", "timestamp", "time", "period", "month"],
        "negative_keywords": ["birth", "expiry", "expire", "due", "ship", "delivery", "created_by", "update"],
    },
    "order_id": {
        "label": "Order / Invoice ID",
        "kind": "id",
        "description": "Unique identifier for orders or invoices (used for accurate AOV & order count).",
        "exact_aliases": [
            "order_id", "invoice_id", "transaction_id", "txn_id", "receipt_id",
            "bill_no", "invoice_no", "order_no", "ticket_id", "sale_id",
        ],
        "keywords": ["order_id", "invoice", "receipt", "txn", "bill_no", "ticket"],
        "negative_keywords": ["product", "customer", "item", "store", "branch", "user"],
    },
    "product": {
        "label": "Product / Item / Service",
        "kind": "categorical",
        "description": "Name or SKU of the product, menu item, or service sold.",
        "exact_aliases": [
            "product", "product_name", "item", "item_name", "sku", "sku_name",
            "service", "service_name", "dish", "menu_item", "goods", "article",
            "description", "product_title", "merchandise",
        ],
        "keywords": ["product", "item", "sku", "dish", "service", "article", "menu"],
        "negative_keywords": ["category", "cost", "price", "id", "qty", "quantity", "group", "type"],
    },
    "category": {
        "label": "Product Category",
        "kind": "categorical",
        "description": "Department, product group, or business line.",
        "exact_aliases": [
            "product_category", "category", "sub_category", "subcategory",
            "department", "product_group", "item_category", "class", "segment",
            "product_line", "division", "type", "group",
        ],
        "keywords": ["category", "cat", "department", "dept", "group", "segment", "line"],
        "negative_keywords": ["expense", "cost", "customer", "region"],
    },
    "quantity": {
        "label": "Quantity / Units Sold",
        "kind": "numeric",
        "description": "Number of units sold per row.",
        "exact_aliases": [
            "quantity", "qty", "units_sold", "unit_sold", "units", "volume",
            "count", "items_sold", "sold_qty", "order_qty", "num_units",
        ],
        "keywords": ["qty", "quantity", "units", "volume", "pcs", "pieces"],
        "negative_keywords": ["price", "cost", "revenue", "sales", "amount", "id", "stock", "inventory"],
    },
    "unit_price": {
        "label": "Unit Selling Price",
        "kind": "numeric",
        "description": "Selling price per single unit.",
        "exact_aliases": [
            "unit_price", "price", "selling_price", "sale_price", "rate",
            "mrp", "unit_selling_price", "item_price", "price_per_unit", "retail_price",
        ],
        "keywords": ["unit_price", "selling_price", "sale_price", "price", "rate", "mrp"],
        "negative_keywords": ["cost", "purchase", "discount", "tax", "total", "revenue", "wholesale"],
    },
    "revenue": {
        "label": "Revenue / Total Sales",
        "kind": "numeric",
        "description": "Total sales revenue for the transaction/row.",
        "exact_aliases": [
            "revenue", "sales", "total_sales", "sales_amount", "total_revenue",
            "net_sales", "gross_sales", "total_amount", "amount", "turnover",
            "sale_amount", "line_total", "order_total", "total_price", "gross_revenue",
            "net_revenue", "income", "grand_total",
        ],
        "keywords": ["revenue", "sales", "turnover", "total_amount", "total_price", "grand_total", "amount"],
        "negative_keywords": ["cost", "expense", "cogs", "tax", "discount", "profit", "margin", "qty", "unit_price", "refund", "return"],
    },
    "cogs": {
        "label": "Cost of Goods Sold (COGS)",
        "kind": "numeric",
        "description": "Direct product/purchase cost for the items sold.",
        "exact_aliases": [
            "cogs", "cost_of_goods_sold", "product_cost", "cost", "purchase_cost",
            "total_cost", "direct_cost", "unit_cost", "manufacturing_cost",
            "goods_cost", "inventory_cost", "material_cost", "food_cost", "cost_price",
        ],
        "keywords": ["cogs", "product_cost", "purchase_cost", "direct_cost", "food_cost", "cost"],
        "negative_keywords": ["operating", "opex", "overhead", "shipping_rev", "admin", "salary", "rent", "marketing", "expense"],
    },
    "operating_expense": {
        "label": "Operating Expenses (OpEx)",
        "kind": "numeric",
        "description": "Indirect business expenses (rent, payroll, utilities, marketing, etc.).",
        "exact_aliases": [
            "operating_expense", "operating_expenses", "opex", "business_expense",
            "expense", "expenses", "overhead", "total_expense", "total_expenses",
            "indirect_cost", "admin_expense", "sgna", "monthly_expense",
        ],
        "keywords": ["operating_expense", "opex", "overhead", "expense", "exp"],
        "negative_keywords": ["category", "type", "name", "cogs", "product_cost", "purchase_cost", "tax"],
    },
    "expense_category": {
        "label": "Expense Category",
        "kind": "categorical",
        "description": "Category label for operating expenses (e.g., Rent, Salaries, Marketing).",
        "exact_aliases": [
            "expense_category", "expense_type", "cost_category", "expense_name",
            "overhead_category", "opex_category",
        ],
        "keywords": ["expense_cat", "expense_type", "exp_type", "cost_cat"],
        "negative_keywords": ["amount", "cost", "total", "value"],
    },
    "discount": {
        "label": "Discount",
        "kind": "numeric",
        "description": "Discount amount applied to the sale.",
        "exact_aliases": ["discount", "discount_amount", "promo_discount", "rebate", "markdown", "disc"],
        "keywords": ["discount", "rebate", "markdown", "promo"],
        "negative_keywords": ["pct", "percent", "rate", "code", "name", "type"],
    },
    "tax": {
        "label": "Tax / GST / VAT",
        "kind": "numeric",
        "description": "Sales tax, VAT, or GST amount.",
        "exact_aliases": ["tax", "tax_amount", "vat", "gst", "sales_tax", "hst", "tax_value"],
        "keywords": ["tax", "vat", "gst", "hst"],
        "negative_keywords": ["rate", "pct", "percent", "id", "code", "exempt"],
    },
    "returns": {
        "label": "Returns / Refunds",
        "kind": "numeric",
        "description": "Returned sales value or refund amount.",
        "exact_aliases": ["returns", "return_amount", "refund", "refund_amount", "sales_return", "returned_amount", "credit_memo"],
        "keywords": ["return", "refund", "chargeback"],
        "negative_keywords": ["reason", "date", "status", "flag", "is_", "policy"],
    },
    "customer": {
        "label": "Customer / Client",
        "kind": "categorical",
        "description": "Customer name, ID, or client account.",
        "exact_aliases": ["customer", "customer_name", "customer_id", "client", "client_name", "buyer", "account", "member_id"],
        "keywords": ["customer", "client", "buyer", "patron", "patient"],
        "negative_keywords": ["type", "segment", "group", "city", "region", "country", "email", "phone"],
    },
    "region": {
        "label": "Region / Market / Country",
        "kind": "categorical",
        "description": "Geographic region, state, territory, or country.",
        "exact_aliases": ["region", "territory", "area", "zone", "state", "country", "market", "province", "city"],
        "keywords": ["region", "territory", "zone", "country", "state", "market", "city", "geo"],
        "negative_keywords": ["branch", "store", "warehouse", "code", "zip", "postal"],
    },
    "branch": {
        "label": "Branch / Store / Location",
        "kind": "categorical",
        "description": "Physical store, branch, outlet, or warehouse.",
        "exact_aliases": ["branch", "branch_name", "store", "store_name", "outlet", "location", "shop", "site", "store_id", "warehouse", "channel"],
        "keywords": ["branch", "store", "outlet", "location", "shop", "site", "warehouse"],
        "negative_keywords": ["manager", "address", "zip", "phone"],
    },
}


def _normalize_col(name: str) -> str:
    """Normalize column headers for resilient matching."""
    text = str(name).strip().lower()
    text = re.sub(r"[\s\-/\.]+", "_", text)
    text = re.sub(r"[^a-z0-9_]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _score_column_for_field(df: pd.DataFrame, col: str, field: str) -> float:
    """Compute a 0.0 - 1.0 match confidence score for a column against a canonical field."""
    spec = CANONICAL_FIELDS[field]
    norm = _normalize_col(col)
    tokens = set(norm.split("_"))

    name_score = 0.0
    if norm in spec["exact_aliases"]:
        name_score = 0.92
    else:
        for alias in spec["exact_aliases"]:
            if norm == alias.replace("_", ""):
                name_score = 0.90
                break
        if name_score == 0.0:
            for kw in spec["keywords"]:
                kw_norm = _normalize_col(kw)
                if kw_norm in tokens:
                    name_score = max(name_score, 0.72)
                elif kw_norm in norm and len(kw_norm) >= 3:
                    name_score = max(name_score, 0.56)

    if name_score == 0.0:
        return 0.0

    # Apply negative keyword penalty
    for neg in spec["negative_keywords"]:
        if neg in tokens or (len(neg) >= 4 and neg in norm):
            # Do not zero out exact aliases like 'product_category' if 'product' isn't the neg
            if norm not in spec["exact_aliases"]:
                name_score *= 0.30

    # Type verification bonus/penalty using sample data
    sample = df[col].dropna().head(150)
    kind = spec["kind"]
    type_factor = 1.0

    if len(sample) > 0:
        if kind == "date":
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                type_factor = 1.10
            else:
                parsed, _ = parse_date_series(sample)
                ratio = parsed.notna().sum() / len(sample)
                if ratio >= 0.8:
                    type_factor = 1.05
                elif ratio >= 0.4:
                    type_factor = 0.70
                else:
                    type_factor = 0.10
        elif kind == "numeric":
            if pd.api.types.is_numeric_dtype(df[col]):
                type_factor = 1.08
            else:
                parsed, _ = parse_numeric_series(sample)
                ratio = parsed.notna().sum() / len(sample)
                if ratio >= 0.8:
                    type_factor = 1.02
                elif ratio >= 0.4:
                    type_factor = 0.60
                else:
                    type_factor = 0.10
        elif kind == "categorical":
            if pd.api.types.is_numeric_dtype(df[col]) and field not in {"customer", "branch"}:
                type_factor = 0.25
            else:
                type_factor = 1.03
        elif kind == "id":
            uniqueness = sample.nunique() / len(sample)
            type_factor = 1.06 if uniqueness > 0.3 else 0.75

    return round(min(name_score * type_factor, 0.99), 3)


def auto_detect_mapping(df: pd.DataFrame) -> Dict[str, Any]:
    """Automatically detect canonical column mappings with confidence scores and ambiguities.

    Returns dict with:
        - mapping: {canonical_field: column_name or None}
        - confidence: {canonical_field: float}
        - candidates: {canonical_field: [(column_name, score), ...]}
        - ambiguities: list of dicts describing ambiguous matches requiring user confirmation
        - missing_capabilities: list of plain-English capability notices
    """
    candidates: Dict[str, List[Tuple[str, float]]] = {}
    for field in CANONICAL_FIELDS:
        scored = []
        for col in df.columns:
            sc = _score_column_for_field(df, col, field)
            if sc >= 0.35:
                scored.append((col, sc))
        scored.sort(key=lambda x: x[1], reverse=True)
        candidates[field] = scored

    # Greedy assignment ordered by highest score to avoid silently assigning same column twice
    all_pairs: List[Tuple[float, str, str]] = []
    for field, scored_list in candidates.items():
        for col, sc in scored_list:
            all_pairs.append((sc, field, col))
    all_pairs.sort(key=lambda x: x[0], reverse=True)

    mapping: Dict[str, Optional[str]] = {f: None for f in CANONICAL_FIELDS}
    confidence: Dict[str, float] = {f: 0.0 for f in CANONICAL_FIELDS}
    assigned_cols: set[str] = set()

    # Reserve strong exact matches first
    for sc, field, col in all_pairs:
        if mapping[field] is not None or col in assigned_cols:
            continue
        if sc >= 0.45:
            mapping[field] = col
            confidence[field] = sc
            assigned_cols.add(col)

    ambiguities = detect_ambiguities(candidates, mapping)
    missing_capabilities = explain_missing_capabilities(mapping)

    return {
        "mapping": mapping,
        "confidence": confidence,
        "candidates": candidates,
        "ambiguities": ambiguities,
        "missing_capabilities": missing_capabilities,
    }


def detect_ambiguities(
    candidates: Dict[str, List[Tuple[str, float]]],
    selected_mapping: Dict[str, Optional[str]],
) -> List[Dict[str, Any]]:
    """Flag fields where multiple plausible columns exist so the user MUST confirm."""
    ambiguities: List[Dict[str, Any]] = []
    critical_fields = {"revenue", "cogs", "operating_expense", "date", "quantity", "unit_price", "product"}

    for field, scored in candidates.items():
        if len(scored) >= 2:
            top_col, top_score = scored[0]
            second_col, second_score = scored[1]
            # Flag ambiguity when top two columns are close or both reasonably strong
            if (field in critical_fields and second_score >= 0.50) or (
                second_score >= 0.60 and (top_score - second_score) <= 0.25
            ):
                label = CANONICAL_FIELDS[field]["label"]
                ambiguities.append(
                    {
                        "field": field,
                        "label": label,
                        "selected": selected_mapping.get(field),
                        "options": [(c, s) for c, s in scored[:4]],
                        "message": (
                            f"Multiple columns could represent **{label}**: "
                            + ", ".join(f"`{c}` ({int(s*100)}%)" for c, s in scored[:3])
                            + f". Currently mapped to `{selected_mapping.get(field) or 'None'}`. Please confirm."
                        ),
                    }
                )

    # Flag generic 'cost' column ambiguity between COGS and Operating Expenses
    cogs_col = selected_mapping.get("cogs")
    opex_col = selected_mapping.get("operating_expense")
    if cogs_col and _normalize_col(cogs_col) in {"cost", "total_cost", "expenses", "expense"} and not opex_col:
        ambiguities.append(
            {
                "field": "cogs",
                "label": "Cost Classification (COGS vs Operating Expense)",
                "selected": cogs_col,
                "options": [(cogs_col, 1.0)],
                "message": (
                    f"Column `{cogs_col}` has a generic name. Please confirm whether it represents "
                    "direct **Cost of Goods Sold (COGS)** or indirect **Operating Expenses** so profit is not misstated."
                ),
            }
        )

    return ambiguities


def explain_missing_capabilities(mapping: Dict[str, Optional[str]]) -> List[str]:
    """Clearly explain what analytics CANNOT be computed from the current mapping."""
    notes: List[str] = []
    has_revenue = bool(mapping.get("revenue")) or (bool(mapping.get("quantity")) and bool(mapping.get("unit_price")))
    if not mapping.get("date"):
        notes.append(
            "Date is not mapped — Daily/Weekly/Monthly/Yearly trends, seasonality, growth rates, and ML Sales Forecasting cannot be calculated."
        )
    if not has_revenue:
        notes.append(
            "Revenue (or Quantity + Unit Selling Price) is not mapped — Total Revenue, AOV, Profit, and Sales Forecasting cannot be calculated."
        )
    if not mapping.get("cogs"):
        notes.append(
            "Cost of Goods Sold (COGS) is not mapped — Gross Profit, Operating Profit, Profit Margin, and Loss-Making Products cannot be calculated."
        )
    if not mapping.get("operating_expense"):
        notes.append(
            "Operating Expenses (OpEx) are not mapped — Operating Profit and Net Operating Margin cannot be calculated (Gross Profit may still be shown if COGS is present)."
        )
    if not mapping.get("product"):
        notes.append("Product/Item is not mapped — Product-wise revenue, best/lowest-selling items, and product forecasts are unavailable.")
    if not mapping.get("category"):
        notes.append("Product Category is not mapped — Category-wise performance breakdown is unavailable.")
    if not mapping.get("region"):
        notes.append("Region is not mapped — Regional sales chart and territory analysis are unavailable.")
    if not mapping.get("branch"):
        notes.append("Branch/Store is not mapped — Branch-wise comparison is unavailable.")
    if not mapping.get("customer"):
        notes.append("Customer is not mapped — Customer-wise sales concentration analysis is unavailable.")
    if not mapping.get("expense_category"):
        notes.append("Expense Category is not mapped — Expense category pie chart requires categorized expense records.")
    return notes


def detect_cost_basis(df: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> str:
    """Heuristically identify whether the mapped COGS column is likely 'unit_cost' or 'total_cogs'."""
    cogs_col = mapping.get("cogs")
    if not cogs_col or cogs_col not in df.columns:
        return "none"
    norm = _normalize_col(cogs_col)
    if any(tok in norm for tok in ("unit_cost", "cost_per_unit", "cost_price", "purchase_price")):
        return "unit_cost"
    # If quantity and revenue exist, compare magnitudes safely
    rev_col = mapping.get("revenue")
    qty_col = mapping.get("quantity")
    if rev_col and qty_col and rev_col in df.columns and qty_col in df.columns:
        rev_s, _ = parse_numeric_series(df[rev_col])
        qty_s, _ = parse_numeric_series(df[qty_col])
        cost_s, _ = parse_numeric_series(df[cogs_col])
        valid = (rev_s > 0) & (qty_s > 1) & (cost_s > 0)
        if valid.sum() >= 5:
            ratio_direct = (cost_s[valid] / rev_s[valid]).median()
            ratio_times_qty = ((cost_s[valid] * qty_s[valid]) / rev_s[valid]).median()
            if ratio_direct < 0.25 and 0.30 <= ratio_times_qty <= 1.25:
                return "unit_cost"
    return "total_cogs"


def get_standardized_frame(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    cogs_is_unit_cost: bool = False,
) -> pd.DataFrame:
    """Return a non-destructive copy containing canonical column names alongside original data."""
    out = pd.DataFrame(index=df.index)
    for field in CANONICAL_FIELDS:
        col = mapping.get(field)
        if col and col in df.columns:
            out[field] = df[col]
        else:
            out[field] = None

    # Parse date
    if mapping.get("date") and mapping["date"] in df.columns:
        out["date"], _ = parse_date_series(out["date"])

    # Parse numeric canonical fields
    for num_field in ("quantity", "unit_price", "revenue", "cogs", "operating_expense", "discount", "tax", "returns"):
        if mapping.get(num_field) and mapping[num_field] in df.columns:
            out[num_field], _ = parse_numeric_series(out[num_field])
        else:
            out[num_field] = pd.Series(float("nan"), index=df.index, dtype=float)

    # Derive revenue from qty * unit_price ONLY if revenue is not mapped
    if not mapping.get("revenue") and mapping.get("quantity") and mapping.get("unit_price"):
        out["revenue"] = out["quantity"] * out["unit_price"]
        out["_revenue_derived"] = True
    else:
        out["_revenue_derived"] = False

    # If user confirms COGS column is per-unit cost and quantity exists, multiply to get total row COGS
    if cogs_is_unit_cost and mapping.get("cogs") and mapping.get("quantity"):
        out["cogs"] = out["cogs"] * out["quantity"].fillna(1.0)

    # Clean text labels lightly without altering meaning
    for txt_field in ("order_id", "product", "category", "expense_category", "customer", "region", "branch"):
        if mapping.get(txt_field) and mapping[txt_field] in df.columns:
            out[txt_field] = out[txt_field].apply(
                lambda v: str(v).strip() if pd.notna(v) and str(v).strip() != "" else None
            )

    return out
