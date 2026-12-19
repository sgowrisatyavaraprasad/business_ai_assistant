"""Non-destructive data quality auditing and user-approved data cleaning module."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.validators import (
    detect_dataset_currencies,
    parse_date_series,
    parse_numeric_series,
)


def audit_data_quality(df: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Inspect dataset quality BEFORE applying any destructive cleaning operations.

    Never modifies `df`. Returns detailed issues, quality score (0-100), and summary tables.
    """
    n_rows = len(df)
    n_cols = len(df.columns)
    issues: List[Dict[str, Any]] = []
    penalty = 0.0

    # 1. Missing values per column
    missing_rows = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        if miss > 0:
            pct = (miss / n_rows) * 100.0 if n_rows else 0.0
            missing_rows.append({"column": col, "missing_count": miss, "missing_pct": round(pct, 2)})
            if col in mapping.values():
                penalty += min(pct * 0.4, 15.0)
            else:
                penalty += min(pct * 0.1, 4.0)

    if missing_rows:
        total_miss = sum(r["missing_count"] for r in missing_rows)
        issues.append(
            {
                "category": "Missing Values",
                "severity": "Warning" if total_miss < n_rows * 0.2 else "High",
                "count": total_miss,
                "details": f"{len(missing_rows)} column(s) contain {total_miss:,} missing cell(s).",
                "recommendation": "Review missing values. Impute numeric gaps carefully or leave blank rather than inventing revenue/cost.",
            }
        )

    # 2. Exact duplicate rows
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        dup_pct = (duplicate_count / n_rows) * 100.0 if n_rows else 0.0
        penalty += min(dup_pct * 0.8 + 2.0, 15.0)
        issues.append(
            {
                "category": "Duplicate Records",
                "severity": "Warning" if dup_pct < 5 else "High",
                "count": duplicate_count,
                "details": f"Found {duplicate_count:,} exact duplicate row(s) ({dup_pct:.1f}% of dataset).",
                "recommendation": "Confirm whether duplicate rows are genuine repeated transactions or accidental exports before removing.",
            }
        )

    # 3. Date validity
    invalid_dates = 0
    date_col = mapping.get("date")
    date_range = None
    if date_col and date_col in df.columns:
        parsed_d, invalid_dates = parse_date_series(df[date_col])
        if invalid_dates > 0:
            penalty += min((invalid_dates / max(n_rows, 1)) * 40.0 + 3.0, 20.0)
            issues.append(
                {
                    "category": "Invalid Dates",
                    "severity": "High",
                    "count": invalid_dates,
                    "details": f"Column '{date_col}' has {invalid_dates:,} unparseable date value(s).",
                    "recommendation": "Inspect invalid date rows before excluding them from time-series analysis.",
                }
            )
        valid_dates = parsed_d.dropna()
        if not valid_dates.empty:
            date_range = (valid_dates.min().strftime("%Y-%m-%d"), valid_dates.max().strftime("%Y-%m-%d"))

    # 4. Numeric formatting & invalid numeric values
    numeric_checks = []
    formatted_currency_cols = []
    for field in ("quantity", "unit_price", "revenue", "cogs", "operating_expense", "discount", "tax", "returns"):
        col = mapping.get(field)
        if not col or col not in df.columns:
            continue
        raw_is_text = not pd.api.types.is_numeric_dtype(df[col])
        parsed_n, bad_count = parse_numeric_series(df[col])
        if raw_is_text:
            formatted_currency_cols.append(col)
        if bad_count > 0:
            penalty += min((bad_count / max(n_rows, 1)) * 30.0 + 2.0, 15.0)
        numeric_checks.append(
            {
                "field": field,
                "column": col,
                "was_text_formatted": raw_is_text,
                "invalid_numeric_count": bad_count,
                "negative_count": int((parsed_n < 0).sum()),
                "zero_count": int((parsed_n == 0).sum()),
            }
        )

    if formatted_currency_cols:
        issues.append(
            {
                "category": "Currency / Text Formatting",
                "severity": "Info",
                "count": len(formatted_currency_cols),
                "details": f"Numeric column(s) stored as formatted text: {', '.join(formatted_currency_cols)}.",
                "recommendation": "Enable 'Convert formatted currency/text columns to numbers' to safely strip symbols and commas.",
            }
        )

    bad_num_total = sum(r["invalid_numeric_count"] for r in numeric_checks)
    if bad_num_total > 0:
        issues.append(
            {
                "category": "Invalid Numeric Values",
                "severity": "High",
                "count": bad_num_total,
                "details": f"Found {bad_num_total:,} non-numeric value(s) inside mapped numeric columns.",
                "recommendation": "Coerce invalid entries to blank/NaN and review those rows manually.",
            }
        )

    # 5. Negative quantity & negative revenue validation
    negative_qty = 0
    negative_rev = 0
    zero_rev = 0
    qty_col = mapping.get("quantity")
    rev_col = mapping.get("revenue")
    if qty_col and qty_col in df.columns:
        q_num, _ = parse_numeric_series(df[qty_col])
        negative_qty = int((q_num < 0).sum())
        if negative_qty > 0:
            penalty += 5.0
            issues.append(
                {
                    "category": "Negative Quantities",
                    "severity": "Warning",
                    "count": negative_qty,
                    "details": f"Found {negative_qty:,} row(s) with negative quantity in '{qty_col}'.",
                    "recommendation": "Negative quantities often represent product returns or credit notes. Preserve them unless confirmed as entry errors.",
                }
            )
    if rev_col and rev_col in df.columns:
        r_num, _ = parse_numeric_series(df[rev_col])
        negative_rev = int((r_num < 0).sum())
        zero_rev = int((r_num == 0).sum())
        if negative_rev > 0:
            penalty += 4.0
            issues.append(
                {
                    "category": "Negative Revenue",
                    "severity": "Warning",
                    "count": negative_rev,
                    "details": f"Found {negative_rev:,} row(s) with negative revenue in '{rev_col}'.",
                    "recommendation": "Verify whether negative revenue rows represent refunds/returns rather than errors.",
                }
            )
        if zero_rev > 0:
            issues.append(
                {
                    "category": "Zero Revenue Rows",
                    "severity": "Info",
                    "count": zero_rev,
                    "details": f"Found {zero_rev:,} row(s) with exactly 0 revenue in '{rev_col}'.",
                    "recommendation": "Zero-revenue rows may be free samples, cancelled orders, or expense-only rows.",
                }
            )

    # 6. Consistency check: Quantity * Unit Selling Price vs Revenue
    consistency_mismatches = 0
    up_col = mapping.get("unit_price")
    disc_col = mapping.get("discount")
    if qty_col and up_col and rev_col and all(c in df.columns for c in (qty_col, up_col, rev_col)):
        q_num, _ = parse_numeric_series(df[qty_col])
        u_num, _ = parse_numeric_series(df[up_col])
        r_num, _ = parse_numeric_series(df[rev_col])
        d_num = parse_numeric_series(df[disc_col])[0].fillna(0.0) if (disc_col and disc_col in df.columns) else 0.0
        expected_gross = q_num * u_num
        expected_net = expected_gross - d_num
        valid_mask = q_num.notna() & u_num.notna() & r_num.notna() & (expected_gross.abs() > 0)
        if valid_mask.sum() > 0:
            diff_gross = (r_num[valid_mask] - expected_gross[valid_mask]).abs()
            diff_net = (r_num[valid_mask] - expected_net[valid_mask]).abs()
            # Tolerance: 2% or 1.0 currency unit (accounts for tax/rounding)
            tol = np.maximum(expected_gross[valid_mask].abs() * 0.02, 1.0)
            mismatch_mask = (diff_gross > tol) & (diff_net > tol)
            consistency_mismatches = int(mismatch_mask.sum())
            if consistency_mismatches > 0:
                issues.append(
                    {
                        "category": "Arithmetic Consistency Check",
                        "severity": "Info",
                        "count": consistency_mismatches,
                        "details": (
                            f"{consistency_mismatches:,} row(s) differ from Quantity × Unit Price "
                            "(beyond 2% tolerance — possibly taxes, discounts, or surcharges)."
                        ),
                        "recommendation": "Confirm whether Revenue is tax-inclusive or net of discounts.",
                    }
                )

    # 7. Outlier detection on revenue (IQR)
    outlier_count = 0
    if rev_col and rev_col in df.columns:
        r_num, _ = parse_numeric_series(df[rev_col])
        r_valid = r_num.dropna()
        if len(r_valid) >= 20:
            q1, q3 = r_valid.quantile(0.25), r_valid.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                upper = q3 + 3.0 * iqr
                lower = q1 - 3.0 * iqr
                outlier_count = int(((r_valid > upper) | (r_valid < lower)).sum())
                if outlier_count > 0:
                    issues.append(
                        {
                            "category": "Extreme Outliers",
                            "severity": "Info",
                            "count": outlier_count,
                            "details": f"{outlier_count:,} extreme transaction value(s) detected outside 3×IQR in '{rev_col}'.",
                            "recommendation": "Do not delete wholesale/bulk transactions blindly — verify if genuine spikes.",
                        }
                    )

    # 8. Multi-currency check
    mapped_cols = [c for c in mapping.values() if c and c in df.columns]
    currencies = detect_dataset_currencies(df, mapped_cols)
    if len(currencies) > 1:
        penalty += 10.0
        issues.append(
            {
                "category": "Multiple Currencies Detected",
                "severity": "High",
                "count": len(currencies),
                "details": f"Multiple currencies found: {', '.join(currencies)}.",
                "recommendation": "Do not aggregate mixed currencies without converting to a single reporting currency first.",
            }
        )

    score = int(round(max(0.0, min(100.0, 100.0 - penalty))))

    return {
        "row_count": n_rows,
        "col_count": n_cols,
        "quality_score": score,
        "date_range": date_range,
        "missing_table": pd.DataFrame(missing_rows) if missing_rows else pd.DataFrame(columns=["column", "missing_count", "missing_pct"]),
        "numeric_checks": pd.DataFrame(numeric_checks) if numeric_checks else pd.DataFrame(),
        "duplicate_count": duplicate_count,
        "invalid_dates": invalid_dates,
        "negative_quantities": negative_qty,
        "negative_revenues": negative_rev,
        "zero_revenues": zero_rev,
        "consistency_mismatches": consistency_mismatches,
        "outlier_count": outlier_count,
        "detected_currencies": currencies,
        "issues": issues,
    }


def clean_dataset(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Apply ONLY user-approved cleaning operations to a copy of the original DataFrame.

    Options:
        - convert_numeric (bool, default True): strip currency symbols/commas & convert mapped numeric columns
        - parse_dates (bool, default True): parse mapped date column
        - trim_text (bool, default True): strip whitespace on text columns
        - drop_duplicates (bool, default False): drop exact duplicate rows
        - drop_invalid_dates (bool, default False): remove rows whose mapped date failed to parse
        - missing_categorical_strategy (str): 'keep' | 'fill_unknown'
        - missing_numeric_strategy (str): 'keep' | 'fill_zero' | 'fill_median'
        - exclude_negative_qty (bool, default False): drop rows with negative quantity
        - exclude_negative_rev (bool, default False): drop rows with negative revenue
    """
    opts = {
        "convert_numeric": True,
        "parse_dates": True,
        "trim_text": True,
        "drop_duplicates": False,
        "drop_invalid_dates": False,
        "missing_categorical_strategy": "keep",
        "missing_numeric_strategy": "keep",
        "exclude_negative_qty": False,
        "exclude_negative_rev": False,
    }
    if options:
        opts.update(options)

    cleaned = df.copy()
    log: List[str] = []
    start_rows = len(cleaned)

    # 1. Trim whitespace in text columns
    if opts["trim_text"]:
        trimmed_cols = 0
        for col in cleaned.select_dtypes(include=["object", "string"]).columns:
            cleaned[col] = cleaned[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
            trimmed_cols += 1
        if trimmed_cols:
            log.append(f"Trimmed leading/trailing whitespace across {trimmed_cols} text column(s).")

    # 2. Convert mapped numeric columns (safe currency/comma stripping)
    if opts["convert_numeric"]:
        converted = []
        for field in ("quantity", "unit_price", "revenue", "cogs", "operating_expense", "discount", "tax", "returns"):
            col = mapping.get(field)
            if col and col in cleaned.columns:
                was_obj = not pd.api.types.is_numeric_dtype(cleaned[col])
                parsed, bad = parse_numeric_series(cleaned[col])
                cleaned[col] = parsed
                if was_obj or bad > 0:
                    converted.append(f"{col} ({bad} unparseable)" if bad else col)
        if converted:
            log.append("Converted numeric/currency formatting in: " + ", ".join(converted) + ".")

    # 3. Parse mapped date column
    date_col = mapping.get("date")
    if opts["parse_dates"] and date_col and date_col in cleaned.columns:
        parsed_d, bad_d = parse_date_series(cleaned[date_col])
        cleaned[date_col] = parsed_d
        log.append(f"Parsed date column '{date_col}' ({bad_d:,} invalid/blank date(s)).")
        if opts["drop_invalid_dates"] and bad_d > 0:
            before = len(cleaned)
            cleaned = cleaned[cleaned[date_col].notna()].copy()
            log.append(f"Removed {before - len(cleaned):,} row(s) with invalid/missing dates.")

    # 4. Drop exact duplicates (only if user opted in)
    if opts["drop_duplicates"]:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().copy()
        removed = before - len(cleaned)
        log.append(f"Removed {removed:,} exact duplicate row(s)." if removed else "No exact duplicate rows to remove.")

    # 5. Exclude negative quantity / revenue (only if user opted in)
    qty_col = mapping.get("quantity")
    if opts["exclude_negative_qty"] and qty_col and qty_col in cleaned.columns:
        q_num, _ = parse_numeric_series(cleaned[qty_col])
        before = len(cleaned)
        cleaned = cleaned[~(q_num < 0)].copy()
        removed = before - len(cleaned)
        if removed:
            log.append(f"Excluded {removed:,} row(s) with negative quantity.")

    rev_col = mapping.get("revenue")
    if opts["exclude_negative_rev"] and rev_col and rev_col in cleaned.columns:
        r_num, _ = parse_numeric_series(cleaned[rev_col])
        before = len(cleaned)
        cleaned = cleaned[~(r_num < 0)].copy()
        removed = before - len(cleaned)
        if removed:
            log.append(f"Excluded {removed:,} row(s) with negative revenue.")

    # 6. Missing categorical values
    if opts["missing_categorical_strategy"] == "fill_unknown":
        filled_cols = []
        for field in ("product", "category", "expense_category", "customer", "region", "branch"):
            col = mapping.get(field)
            if col and col in cleaned.columns:
                miss = int(cleaned[col].isna().sum())
                if miss > 0:
                    cleaned[col] = cleaned[col].fillna("Unknown")
                    filled_cols.append(f"{col} ({miss})")
        if filled_cols:
            log.append("Filled missing categorical labels with 'Unknown' in: " + ", ".join(filled_cols) + ".")

    # 7. Missing numeric values
    num_strat = opts["missing_numeric_strategy"]
    if num_strat in {"fill_zero", "fill_median"}:
        filled_num = []
        for field in ("quantity", "unit_price", "revenue", "cogs", "operating_expense", "discount", "tax", "returns"):
            col = mapping.get(field)
            if col and col in cleaned.columns and pd.api.types.is_numeric_dtype(cleaned[col]):
                miss = int(cleaned[col].isna().sum())
                if miss > 0:
                    fill_val = 0.0 if num_strat == "fill_zero" else float(cleaned[col].median() or 0.0)
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    filled_num.append(f"{col} ({miss} -> {fill_val:,.2f})")
        if filled_num:
            label = "0" if num_strat == "fill_zero" else "column median"
            log.append(f"Filled missing numeric values using {label} in: " + ", ".join(filled_num) + ".")

    if not log:
        log.append("No modifying cleaning operations were selected. Dataset preserved as uploaded.")

    cleaned.reset_index(drop=True, inplace=True)
    log.append(f"Rows before cleaning: {start_rows:,} | Rows after cleaning: {len(cleaned):,}.")
    return cleaned, log
