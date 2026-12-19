"""Universal data loading and dataset inspection module.

Supports CSV, XLSX, and XLS files including multi-sheet Excel workbooks.
"""

from __future__ import annotations

import csv
import io
import os
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from utils.validators import (
    detect_dataset_currencies,
    parse_date_series,
    parse_numeric_series,
    validate_dataframe,
    validate_file_extension,
)

FileSource = Union[str, bytes, BinaryIO]


def _read_bytes(source: FileSource) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, str):
        with open(source, "rb") as f:
            return f.read()
    pos = source.tell() if hasattr(source, "tell") else None
    data = source.read()
    if pos is not None and hasattr(source, "seek"):
        source.seek(pos)
    return data if isinstance(data, bytes) else data.encode("utf-8")


def _detect_csv_delimiter(sample_text: str) -> str:
    """Heuristically detect CSV delimiter using csv.Sniffer with safe fallback."""
    try:
        dialect = csv.Sniffer().sniff(sample_text[:8192], delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        counts = {d: sample_text.count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def get_excel_sheet_names(source: FileSource, filename: str) -> Tuple[List[str], Optional[str]]:
    """Return list of sheet names in an Excel file, or an error message."""
    ok, ext = validate_file_extension(filename)
    if not ok:
        return [], ext
    if ext == ".csv":
        return [], None

    try:
        raw = _read_bytes(source)
        if not raw:
            return [], "The uploaded Excel file is empty (0 bytes)."
        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        try:
            excel = pd.ExcelFile(io.BytesIO(raw), engine=engine)
            return list(excel.sheet_names), None
        except ImportError:
            if ext == ".xls":
                return (
                    [],
                    "Reading legacy .xls files requires the 'xlrd' package. "
                    "Please install it (`pip install xlrd`) or save the workbook as .xlsx.",
                )
            return [], "Reading .xlsx files requires 'openpyxl'. Please install it (`pip install openpyxl`)."
    except Exception as exc:
        return [], f"Unable to read Excel workbook sheets: {exc}"


def load_dataset(
    source: FileSource,
    filename: str,
    sheet_name: Optional[Union[str, int]] = 0,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any], Optional[str]]:
    """Load a CSV, XLSX, or XLS dataset safely.

    Returns:
        (dataframe, metadata, error_message)
    """
    ok, ext_or_err = validate_file_extension(filename)
    if not ok:
        return None, {}, ext_or_err
    ext = ext_or_err

    try:
        raw = _read_bytes(source)
    except FileNotFoundError:
        return None, {}, f"File not found: '{filename}'."
    except Exception as exc:
        return None, {}, f"Could not read file '{filename}': {exc}"

    if not raw or len(raw.strip()) == 0:
        return None, {}, "The uploaded file is completely empty (0 bytes)."

    metadata: Dict[str, Any] = {
        "file_name": os.path.basename(filename),
        "file_type": ext.lstrip(".").upper(),
        "file_size_bytes": len(raw),
        "sheet_name": None,
        "encoding": None,
        "delimiter": None,
    }

    try:
        if ext == ".csv":
            df = None
            last_err = None
            for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    text_sample = raw[:16384].decode(enc)
                    delimiter = _detect_csv_delimiter(text_sample)
                    candidate = pd.read_csv(
                        io.BytesIO(raw),
                        encoding=enc,
                        delimiter=delimiter,
                        low_memory=False,
                    )
                    df = candidate
                    metadata["encoding"] = enc
                    metadata["delimiter"] = delimiter
                    break
                except UnicodeDecodeError as exc:
                    last_err = exc
                    continue
                except pd.errors.EmptyDataError:
                    return None, metadata, "The uploaded CSV file contains no data or headers."
                except pd.errors.ParserError as exc:
                    last_err = exc
                    continue
            if df is None:
                return None, metadata, f"Failed to parse CSV file: {last_err}"
        else:
            engine = "openpyxl" if ext == ".xlsx" else "xlrd"
            selected_sheet = sheet_name if sheet_name is not None else 0
            try:
                excel = pd.ExcelFile(io.BytesIO(raw), engine=engine)
                if not excel.sheet_names:
                    return None, metadata, "The Excel file contains no sheets."
                if isinstance(selected_sheet, int):
                    if selected_sheet < 0 or selected_sheet >= len(excel.sheet_names):
                        selected_sheet = 0
                    actual_sheet = excel.sheet_names[selected_sheet]
                else:
                    actual_sheet = selected_sheet if selected_sheet in excel.sheet_names else excel.sheet_names[0]
                df = pd.read_excel(excel, sheet_name=actual_sheet)
                metadata["sheet_name"] = actual_sheet
                metadata["available_sheets"] = list(excel.sheet_names)
            except ImportError:
                if ext == ".xls":
                    return (
                        None,
                        metadata,
                        "Legacy .xls files require 'xlrd'. Run `pip install xlrd` or convert to .xlsx / .csv.",
                    )
                return None, metadata, "Excel .xlsx files require 'openpyxl'. Run `pip install openpyxl`."
    except Exception as exc:
        return None, metadata, f"Error while reading '{filename}': {exc}"

    # Drop completely empty unnamed spacer columns/rows safely only for header cleanliness
    df.columns = [str(c).strip() if str(c).strip() else f"Column_{i+1}" for i, c in enumerate(df.columns)]
    # Deduplicate identical column headers if present
    seen: Dict[str, int] = {}
    unique_cols: List[str] = []
    for col in df.columns:
        if col in seen:
            seen[col] += 1
            unique_cols.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            unique_cols.append(col)
    df.columns = unique_cols

    valid, msg = validate_dataframe(df, min_rows=1)
    if not valid:
        return None, metadata, msg

    metadata["row_count"] = int(len(df))
    metadata["col_count"] = int(len(df.columns))
    return df, metadata, None


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform a comprehensive structural inspection of an uploaded DataFrame."""
    n_rows, n_cols = df.shape
    missing_counts = df.isna().sum()
    missing_total = int(missing_counts.sum())
    dup_count = int(df.duplicated().sum())

    date_cols: List[str] = []
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    numeric_like_text_cols: List[str] = []
    col_profiles: List[Dict[str, Any]] = []

    date_name_hints = ("date", "time", "day", "month", "year", "timestamp", "period", "week")

    for col in df.columns:
        series = df[col]
        dtype_str = str(series.dtype)
        non_null = int(series.notna().sum())
        miss = int(series.isna().sum())
        miss_pct = round((miss / n_rows) * 100.0, 2) if n_rows else 0.0
        nunique = int(series.nunique(dropna=True))

        detected_kind = "text/categorical"
        sample_vals = [str(v) for v in series.dropna().head(3).tolist()]

        if pd.api.types.is_datetime64_any_dtype(series):
            date_cols.append(col)
            detected_kind = "date"
        elif pd.api.types.is_numeric_dtype(series):
            # Guard against YYYYMMDD integers being confused with plain metrics
            if any(h in col.lower() for h in ("date",)) and nunique > 1:
                parsed, _ = parse_date_series(series)
                if non_null > 0 and parsed.notna().sum() / non_null >= 0.8:
                    date_cols.append(col)
                    detected_kind = "date"
                else:
                    numeric_cols.append(col)
                    detected_kind = "numeric"
            else:
                numeric_cols.append(col)
                detected_kind = "numeric"
        else:
            # Inspect object/string columns carefully
            sample_s = series.dropna().head(150)
            if len(sample_s) > 0:
                col_low = col.lower()
                # Check date parsing
                if any(h in col_low for h in date_name_hints) or sample_s.astype(str).str.contains(
                    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", regex=True
                ).mean() > 0.6:
                    parsed_d, _ = parse_date_series(sample_s)
                    if parsed_d.notna().sum() / len(sample_s) >= 0.75:
                        date_cols.append(col)
                        detected_kind = "date (string)"

                if detected_kind == "text/categorical":
                    parsed_n, _ = parse_numeric_series(sample_s)
                    if parsed_n.notna().sum() / len(sample_s) >= 0.8:
                        numeric_like_text_cols.append(col)
                        numeric_cols.append(col)
                        detected_kind = "numeric (formatted text)"
                    else:
                        categorical_cols.append(col)
                        detected_kind = "categorical"
            else:
                categorical_cols.append(col)

        col_profiles.append(
            {
                "column": col,
                "dtype": dtype_str,
                "detected_type": detected_kind,
                "non_null": non_null,
                "missing": miss,
                "missing_pct": miss_pct,
                "unique_values": nunique,
                "sample_values": ", ".join(sample_vals)[:80],
            }
        )

    currencies = detect_dataset_currencies(df)

    # Identify likely product / category columns
    product_hint_cols = [
        c
        for c in categorical_cols
        if any(k in c.lower() for k in ("product", "item", "sku", "goods", "service", "menu", "dish", "article"))
    ]
    category_hint_cols = [
        c
        for c in categorical_cols
        if any(k in c.lower() for k in ("category", "dept", "department", "group", "type", "segment", "line", "class"))
    ]

    memory_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 1)

    return {
        "rows": n_rows,
        "columns": n_cols,
        "column_names": list(df.columns),
        "missing_total": missing_total,
        "missing_pct_overall": round((missing_total / (n_rows * n_cols)) * 100.0, 2) if (n_rows * n_cols) else 0.0,
        "duplicate_rows": dup_count,
        "date_columns": date_cols,
        "numeric_columns": numeric_cols,
        "numeric_like_text_columns": numeric_like_text_cols,
        "categorical_columns": categorical_cols,
        "product_candidates": product_hint_cols,
        "category_candidates": category_hint_cols,
        "detected_currencies": currencies,
        "memory_kb": memory_kb,
        "column_profiles": col_profiles,
        "profile_df": pd.DataFrame(col_profiles),
    }
