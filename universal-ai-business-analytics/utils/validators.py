"""Validation, parsing, currency detection, and safe math helpers."""

from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")

CURRENCY_SYMBOLS: Dict[str, str] = {
    "$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "₹": "INR",
    "INR": "INR",
    "RS.": "INR",
    "RS ": "INR",
    "¥": "JPY",
    "JPY": "JPY",
    "CAD": "CAD",
    "AUD": "AUD",
    "CHF": "CHF",
    "AED": "AED",
    "SGD": "SGD",
}

CURRENCY_TO_SYMBOL: Dict[str, str] = {
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "INR": "₹",
    "JPY": "¥",
    "CAD": "CA$",
    "AUD": "A$",
    "CHF": "CHF ",
    "AED": "AED ",
    "SGD": "S$",
}

_NUMERIC_CLEAN_RE = re.compile(r"[^\d.\-+()]")
_CURRENCY_TOKEN_RE = re.compile(
    r"(?:\b(USD|EUR|GBP|INR|JPY|CAD|AUD|CHF|AED|SGD)\b|([$€£₹¥])|(\bRs\.?\s))",
    re.IGNORECASE,
)


def validate_file_extension(filename: str) -> Tuple[bool, str]:
    """Validate that an uploaded filename has a supported extension."""
    if not filename or not isinstance(filename, str):
        return False, "No file name provided. Please upload a CSV, XLSX, or XLS file."
    ext = os.path.splitext(filename.lower())[1]
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(e.upper().lstrip(".") for e in SUPPORTED_EXTENSIONS)
        return (
            False,
            f"Unsupported file format '{ext or 'unknown'}'. Please upload one of: {allowed}.",
        )
    return True, ext


def validate_dataframe(df: Optional[pd.DataFrame], min_rows: int = 1) -> Tuple[bool, str]:
    """Check that a DataFrame is present, non-empty, and has enough rows."""
    if df is None:
        return False, "No dataset is loaded yet. Please upload a file first."
    if not isinstance(df, pd.DataFrame):
        return False, "Invalid dataset object encountered."
    if df.empty or len(df.columns) == 0:
        return False, "The uploaded file is empty or contains no readable columns."
    if len(df) < min_rows:
        return (
            False,
            f"The dataset has only {len(df)} row(s), but at least {min_rows} row(s) are required.",
        )
    return True, ""


def safe_divide(numerator: Optional[float], denominator: Optional[float], default: Optional[float] = None) -> Optional[float]:
    """Safely divide two numbers, returning default on zero/None/NaN/inf."""
    try:
        if numerator is None or denominator is None:
            return default
        num = float(numerator)
        den = float(denominator)
        if not (math.isfinite(num) and math.isfinite(den)) or den == 0.0:
            return default
        result = num / den
        return result if math.isfinite(result) else default
    except (TypeError, ValueError, ZeroDivisionError):
        return default


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Safely convert a value to a finite float."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    try:
        if isinstance(value, str):
            parsed = parse_single_number(value)
            return parsed if parsed is not None else default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def parse_single_number(value: Any) -> Optional[float]:
    """Parse a single string/numeric value handling currency symbols, commas, %, and accounting negatives."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "null", "none", "n/a", "na", "-", "--"}:
        return None

    is_negative = False
    if text.startswith("(") and text.endswith(")"):
        is_negative = True
        text = text[1:-1].strip()

    is_percent = text.endswith("%")
    if is_percent:
        text = text[:-1].strip()

    # Remove currency symbols and word tokens (e.g., USD, Rs.)
    text = _CURRENCY_TOKEN_RE.sub("", text)
    # Remove spaces and grouping separators cleanly
    cleaned = _NUMERIC_CLEAN_RE.sub("", text.replace(",", "").replace(" ", ""))
    if cleaned in {"", "-", "+", ".", "-.", "+."}:
        return None
    # Handle multiple minus signs or malformed strings
    if cleaned.count(".") > 1:
        return None
    try:
        num = float(cleaned)
    except ValueError:
        return None
    if is_negative:
        num = -abs(num)
    if is_percent:
        num = num / 100.0
    return num if math.isfinite(num) else None


def parse_numeric_series(series: pd.Series) -> Tuple[pd.Series, int]:
    """Convert a pandas Series to numeric, counting how many non-null entries failed to parse."""
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        invalid_count = int(series.notna().sum() - numeric.notna().sum())
        return numeric.astype(float), max(invalid_count, 0)

    non_null_mask = series.notna() & (series.astype(str).str.strip() != "")
    parsed = series.apply(parse_single_number)
    numeric = pd.to_numeric(parsed, errors="coerce").astype(float)
    invalid_count = int(non_null_mask.sum() - numeric.notna().sum())
    return numeric, max(invalid_count, 0)


def detect_currencies_in_series(series: pd.Series, sample_size: int = 500) -> List[str]:
    """Detect currency codes present in a text/mixed series."""
    if pd.api.types.is_numeric_dtype(series):
        return []
    sample = series.dropna().astype(str).head(sample_size)
    found: set[str] = set()
    for val in sample:
        for match in _CURRENCY_TOKEN_RE.finditer(val):
            token = (match.group(1) or match.group(2) or match.group(3) or "").strip().upper()
            if token in CURRENCY_SYMBOLS:
                found.add(CURRENCY_SYMBOLS[token])
            elif token.startswith("RS"):
                found.add("INR")
    return sorted(found)


def detect_dataset_currencies(df: pd.DataFrame, numeric_candidate_cols: Optional[Iterable[str]] = None) -> List[str]:
    """Scan mapped/object columns in a DataFrame for currency symbols or explicit currency columns."""
    found: set[str] = set()
    cols_to_check = list(numeric_candidate_cols) if numeric_candidate_cols else list(df.columns)
    for col in cols_to_check:
        if col in df.columns:
            found.update(detect_currencies_in_series(df[col]))

    # Check explicit Currency column if present
    for col in df.columns:
        low = str(col).strip().lower()
        if low in {"currency", "currency_code", "curr", "ccy"}:
            unique_vals = df[col].dropna().astype(str).str.strip().str.upper().unique()[:10]
            for val in unique_vals:
                if val in CURRENCY_SYMBOLS:
                    found.add(CURRENCY_SYMBOLS[val])
                elif len(val) == 3 and val.isalpha():
                    found.add(val)
    return sorted(found)


def get_currency_symbol(currency_code: Optional[str], fallback: str = "$") -> str:
    """Return display symbol for a currency code."""
    if not currency_code:
        return fallback
    code = currency_code.strip().upper()
    return CURRENCY_TO_SYMBOL.get(code, f"{code} ")


def format_currency(value: Optional[float], symbol: str = "$", decimals: int = 2) -> str:
    """Format a monetary number safely for UI display."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "N/A"
    if value < 0:
        return f"-{symbol}{abs(value):,.{decimals}f}"
    return f"{symbol}{value:,.{decimals}f}"


def format_number(value: Optional[float], decimals: int = 0) -> str:
    """Format a plain number safely for UI display."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "N/A"
    return f"{value:,.{decimals}f}"


def format_percent(value: Optional[float], decimals: int = 1) -> str:
    """Format a percentage value (already on 0-100 scale) safely."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "N/A"
    return f"{value:,.{decimals}f}%"


def parse_date_series(series: pd.Series) -> Tuple[pd.Series, int]:
    """Parse a series into datetime64 robustly, returning (parsed_series, invalid_non_null_count)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce"), int(series.isna().sum())

    non_null_mask = series.notna() & (series.astype(str).str.strip() != "")
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(series, errors="coerce")

    # If dayfirst yields meaningfully more valid dates, switch to dayfirst
    valid_default = int(parsed.notna().sum())
    if non_null_mask.sum() > 0 and valid_default < non_null_mask.sum() * 0.9:
        try:
            parsed_df = pd.to_datetime(series, errors="coerce", dayfirst=True, format="mixed")
        except (TypeError, ValueError):
            parsed_df = pd.to_datetime(series, errors="coerce", dayfirst=True)
        if int(parsed_df.notna().sum()) > valid_default:
            parsed = parsed_df

    invalid_count = int(non_null_mask.sum() - parsed.notna().sum())
    return parsed, max(invalid_count, 0)


def validate_column_mapping(mapping: Dict[str, Optional[str]], available_columns: Iterable[str]) -> Tuple[bool, List[str], List[str]]:
    """Validate user-selected column mapping.

    Returns:
        (is_valid, errors, warnings)
    """
    col_set = set(available_columns)
    errors: List[str] = []
    warnings: List[str] = []

    used_cols: Dict[str, List[str]] = {}
    for field, col in mapping.items():
        if not col:
            continue
        if col not in col_set:
            errors.append(f"Mapped column '{col}' for '{field}' does not exist in the dataset.")
            continue
        used_cols.setdefault(col, []).append(field)

    # Disallow mapping the exact same column to two incompatible financial fields
    for col, fields in used_cols.items():
        if len(fields) > 1:
            warnings.append(
                f"Column '{col}' is mapped to multiple fields ({', '.join(fields)}). "
                "Please verify this will not double-count values."
            )
            if "revenue" in fields and ("cogs" in fields or "operating_expense" in fields):
                errors.append(
                    f"Column '{col}' cannot be mapped to both Revenue and Cost/Expense fields."
                )
            if "cogs" in fields and "operating_expense" in fields:
                errors.append(
                    f"Column '{col}' cannot be mapped to both COGS and Operating Expenses (would double-count)."
                )

    if not mapping.get("revenue"):
        warnings.append(
            "No Revenue/Sales column is mapped. Revenue, profit, and sales forecasting require a revenue column "
            "(or both Quantity and Unit Selling Price)."
        )
        if mapping.get("quantity") and mapping.get("unit_price"):
            warnings.append(
                "Revenue can be estimated from Quantity × Unit Selling Price (before discounts/taxes/returns)."
            )
    if not mapping.get("date"):
        warnings.append(
            "No Date column is mapped. Time-series trends, growth rates, and sales predictions will be unavailable."
        )

    return len(errors) == 0, errors, warnings


def validate_forecast_history(n_periods: int, freq: str = "D") -> Tuple[bool, str]:
    """Validate whether sufficient chronological periods exist for ML forecasting."""
    min_req = {"D": 14, "W": 8, "MS": 6, "M": 6}.get(freq, 10)
    recommended = {"D": 60, "W": 24, "MS": 18, "M": 18}.get(freq, 30)
    if n_periods < min_req:
        label = {"D": "days", "W": "weeks", "MS": "months", "M": "months"}.get(freq, "periods")
        return (
            False,
            f"Insufficient historical data: found only {n_periods} {label}. "
            f"At least {min_req} {label} are required for reliable chronological validation "
            f"(recommended: {recommended}+ {label}).",
        )
    if n_periods < recommended:
        label = {"D": "days", "W": "weeks", "MS": "months", "M": "months"}.get(freq, "periods")
        return (
            True,
            f"Limited history ({n_periods} {label}). Forecasts are generated but carry higher uncertainty "
            f"(recommended: {recommended}+ {label}).",
        )
    return True, ""


def sanitize_filename(name: str, default: str = "report") -> str:
    """Create a filesystem-safe slug for exported files and models."""
    if not name:
        return default
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(name).strip()).strip("_")
    return cleaned[:80] or default
