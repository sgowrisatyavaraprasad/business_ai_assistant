"""Report generation module supporting formatted Excel (.xlsx) and pure-Python PDF (.pdf) exports.

Reports supported:
- Financial Analysis Report
- Sales Analysis Report
- Sales Prediction Report
- Profit and Loss Report
- Data Quality Report
- Complete Executive Bundle (Excel)
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from utils.validators import format_currency, format_percent, sanitize_filename

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


# ---------------------------------------------------------------------------
# Minimal, self-contained pure-Python PDF 1.4 writer (zero extra dependencies)
# ---------------------------------------------------------------------------

def _pdf_escape(text: str) -> str:
    """Escape text safely for PDF Latin-1 Helvetica strings."""
    cleaned = (
        str(text)
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2022", "*")
        .replace("\u20b9", "INR ")
        .replace("\u20ac", "EUR ")
        .replace("\u00a3", "GBP ")
        .replace("\u00a5", "JPY ")
        .replace("\u00d7", "x")
        .replace("\u2192", "->")
    )
    cleaned = cleaned.encode("latin-1", errors="replace").decode("latin-1")
    return cleaned.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_text(text: str, max_chars: int = 88) -> List[str]:
    words = str(text).split()
    lines: List[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w[:max_chars]
    if cur:
        lines.append(cur)
    return lines or [""]


class _SimplePDFBuilder:
    """Clean corporate Letter-size PDF 1.4 generator using built-in Helvetica fonts."""

    PAGE_W = 612
    PAGE_H = 792
    MARGIN = 42

    def __init__(self, title: str, subtitle: str = "") -> None:
        self.title = title
        self.subtitle = subtitle
        self.pages: List[List[str]] = []
        self._ops: List[str] = []
        self.y = self.PAGE_H - self.MARGIN
        self._new_page(first=True)

    def _new_page(self, first: bool = False) -> None:
        if self._ops:
            self.pages.append(self._ops)
        self._ops = []
        self.y = self.PAGE_H - self.MARGIN

        if first:
            # Navy header banner
            self._ops.append("0.118 0.227 0.541 rg")
            self._ops.append(f"0 {self.PAGE_H - 96} {self.PAGE_W} 96 re f")
            self._ops.append("1 1 1 rg")
            self._text(self.MARGIN, self.PAGE_H - 42, self.title[:68], font="F2", size=18)
            if self.subtitle:
                self._ops.append("0.85 0.90 0.98 rg")
                self._text(self.MARGIN, self.PAGE_H - 64, self.subtitle[:96], font="F1", size=9.5)
            gen = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            self._text(self.MARGIN, self.PAGE_H - 80, gen, font="F1", size=8.5)
            self._ops.append("0 0 0 rg")
            self.y = self.PAGE_H - 118
        else:
            # Subtle running header
            self._ops.append("0.118 0.227 0.541 rg")
            self._ops.append(f"{self.MARGIN} {self.PAGE_H - 36} {self.PAGE_W - 2*self.MARGIN} 1.5 re f")
            self._ops.append("0.35 0.40 0.48 rg")
            self._text(self.MARGIN, self.PAGE_H - 28, self.title[:70], font="F2", size=9)
            self._ops.append("0 0 0 rg")
            self.y = self.PAGE_H - 56

    def _ensure_space(self, needed: float) -> None:
        if self.y - needed < 54:
            self._new_page(first=False)

    def _text(self, x: float, y: float, text: str, font: str = "F1", size: float = 9.5) -> None:
        self._ops.append(f"BT /{font} {size} Tf {x:.1f} {y:.1f} Td ({_pdf_escape(text)}) Tj ET")

    def add_section(self, heading: str) -> None:
        self._ensure_space(34)
        self.y -= 8
        self._ops.append("0.118 0.227 0.541 rg")
        self._text(self.MARGIN, self.y, heading, font="F2", size=12)
        self.y -= 5
        self._ops.append("0.80 0.84 0.90 rg")
        self._ops.append(f"{self.MARGIN} {self.y:.1f} {self.PAGE_W - 2*self.MARGIN} 1 re f")
        self._ops.append("0.15 0.20 0.28 rg")
        self.y -= 13

    def add_paragraph(self, text: str, size: float = 9.2, color: Tuple[float, float, float] = (0.18, 0.23, 0.31)) -> None:
        lines = _wrap_text(text, max_chars=96 if size <= 9.5 else 80)
        self._ensure_space(len(lines) * 13 + 4)
        self._ops.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg")
        for line in lines:
            self._ensure_space(14)
            self._text(self.MARGIN, self.y, line, font="F1", size=size)
            self.y -= 12.5
        self.y -= 3

    def add_kpi_cards(self, items: List[Tuple[str, str, str]]) -> None:
        """Render KPI cards in rows of 3: (label, value, tag)."""
        cols = 3
        gap = 10
        usable = self.PAGE_W - 2 * self.MARGIN
        card_w = (usable - gap * (cols - 1)) / cols
        card_h = 46

        for i in range(0, len(items), cols):
            self._ensure_space(card_h + 12)
            row_items = items[i : i + cols]
            for j, (label, val, tag) in enumerate(row_items):
                cx = self.MARGIN + j * (card_w + gap)
                cy = self.y - card_h
                self._ops.append("0.96 0.97 0.99 rg")
                self._ops.append(f"{cx:.1f} {cy:.1f} {card_w:.1f} {card_h:.1f} re f")
                self._ops.append("0.83 0.87 0.92 RG 0.7 w")
                self._ops.append(f"{cx:.1f} {cy:.1f} {card_w:.1f} {card_h:.1f} re S")
                self._ops.append("0.118 0.227 0.541 rg")
                self._ops.append(f"{cx:.1f} {cy + card_h - 3:.1f} {card_w:.1f} 3 re f")

                self._ops.append("0.39 0.45 0.55 rg")
                self._text(cx + 8, cy + card_h - 15, label[:28], font="F1", size=7.8)
                self._ops.append("0.06 0.09 0.16 rg")
                self._text(cx + 8, cy + 16, str(val)[:22], font="F2", size=11.5)
                if tag:
                    self._ops.append("0.05 0.58 0.53 rg")
                    self._text(cx + 8, cy + 6, tag[:26], font="F1", size=6.8)
            self.y -= card_h + 10

    def add_bar_visual(self, title: str, bars: List[Tuple[str, float]], value_prefix: str = "$") -> None:
        """Render a crisp vector horizontal bar chart directly inside the PDF."""
        if not bars:
            return
        max_abs = max(abs(v) for _, v in bars) or 1.0
        row_h = 16
        self._ensure_space(len(bars) * row_h + 26)
        self._ops.append("0.15 0.20 0.28 rg")
        self._text(self.MARGIN, self.y, title, font="F2", size=9.5)
        self.y -= 14

        label_w = 135
        bar_max_w = 290
        for label, val in bars[:10]:
            self._ensure_space(row_h + 2)
            self._ops.append("0.20 0.25 0.33 rg")
            self._text(self.MARGIN, self.y, str(label)[:24], font="F1", size=8.0)
            bw = (abs(val) / max_abs) * bar_max_w
            if val >= 0:
                self._ops.append("0.118 0.227 0.541 rg")
            else:
                self._ops.append("0.863 0.149 0.149 rg")
            self._ops.append(f"{self.MARGIN + label_w:.1f} {self.y - 2:.1f} {max(bw, 2):.1f} 9.5 re f")
            self._ops.append("0.15 0.20 0.28 rg")
            self._text(self.MARGIN + label_w + max(bw, 2) + 6, self.y, f"{value_prefix}{val:,.0f}", font="F1", size=7.8)
            self.y -= row_h
        self.y -= 4

    def add_table(self, df: pd.DataFrame, max_rows: int = 18) -> None:
        if df is None or df.empty:
            self.add_paragraph("No tabular records available for this section.")
            return
        work = df.head(max_rows).copy()
        cols = list(work.columns)[:6]
        n_cols = len(cols)
        usable = self.PAGE_W - 2 * self.MARGIN
        col_w = usable / max(n_cols, 1)
        row_h = 15

        def _draw_header() -> None:
            self._ops.append("0.118 0.227 0.541 rg")
            self._ops.append(f"{self.MARGIN} {self.y - 12:.1f} {usable:.1f} {row_h:.1f} re f")
            self._ops.append("1 1 1 rg")
            for idx, c in enumerate(cols):
                self._text(self.MARGIN + idx * col_w + 4, self.y - 8, str(c)[:20], font="F2", size=7.5)
            self.y -= row_h

        self._ensure_space(row_h * 3)
        _draw_header()

        max_chars = max(8, int(col_w / 4.4))
        for r_idx, (_, row) in enumerate(work.iterrows()):
            if self.y - row_h < 54:
                self._new_page(first=False)
                _draw_header()
            if r_idx % 2 == 1:
                self._ops.append("0.96 0.97 0.99 rg")
                self._ops.append(f"{self.MARGIN} {self.y - 12:.1f} {usable:.1f} {row_h:.1f} re f")
            self._ops.append("0.15 0.20 0.28 rg")
            for c_idx, c in enumerate(cols):
                val = row[c]
                if isinstance(val, float):
                    txt = "N/A" if pd.isna(val) else f"{val:,.2f}"
                elif isinstance(val, pd.Timestamp):
                    txt = val.strftime("%Y-%m-%d")
                elif val is None or (not isinstance(val, str) and pd.isna(val)):
                    txt = "N/A"
                else:
                    txt = str(val)
                self._text(self.MARGIN + c_idx * col_w + 4, self.y - 8, txt[:max_chars], font="F1", size=7.2)
            self.y -= row_h
        if len(df) > max_rows:
            self.add_paragraph(f"... showing first {max_rows} of {len(df)} rows (see Excel export for full table).", size=7.8)
        self.y -= 6

    def build(self) -> bytes:
        if self._ops:
            self.pages.append(self._ops)
            self._ops = []

        total_pages = len(self.pages)
        # Add footers to every page
        for i, ops in enumerate(self.pages, start=1):
            ops.append("0.80 0.84 0.90 rg")
            ops.append(f"{self.MARGIN} 34 {self.PAGE_W - 2*self.MARGIN} 0.7 re f")
            ops.append("0.45 0.50 0.58 rg")
            footer_txt = "Universal AI Business Analytics & Sales Prediction System | Actuals vs Estimates clearly labeled"
            ops.append(f"BT /F1 7.2 Tf {self.MARGIN} 22 Td ({_pdf_escape(footer_txt)}) Tj ET")
            pg_txt = f"Page {i} of {total_pages}"
            ops.append(f"BT /F1 7.5 Tf {self.PAGE_W - self.MARGIN - 50} 22 Td ({_pdf_escape(pg_txt)}) Tj ET")

        objects: List[bytes] = []
        # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        page_ids = []
        objects.append(b"")  # placeholder for Pages
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

        for ops in self.pages:
            stream_data = "\n".join(ops).encode("latin-1", errors="replace")
            content_obj = (
                f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
                + stream_data
                + b"\nendstream"
            )
            objects.append(content_obj)
            content_id = len(objects)
            page_obj = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.PAGE_W} {self.PAGE_H}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
            objects.append(page_obj)
            page_ids.append(len(objects))

        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

        buf = io.BytesIO()
        buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for idx, obj in enumerate(objects, start=1):
            offsets.append(buf.tell())
            buf.write(f"{idx} 0 obj\n".encode("ascii"))
            buf.write(obj)
            buf.write(b"\nendobj\n")

        xref_pos = buf.tell()
        buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        buf.write(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
        buf.write(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode("ascii")
        )
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Excel formatting helpers
# ---------------------------------------------------------------------------

def _write_styled_sheet(wb: openpyxl.Workbook, title: str, df: pd.DataFrame, header_note: str = "") -> None:
    safe_title = sanitize_filename(title, "Sheet")[:31]
    ws = wb.create_sheet(title=safe_title)
    navy_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    zebra_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    white_bold = Font(color="FFFFFF", bold=True, size=10)
    title_font = Font(color="1E3A8A", bold=True, size=13)
    note_font = Font(color="475569", italic=True, size=9)

    start_row = 1
    ws.cell(row=1, column=1, value=title).font = title_font
    start_row = 2
    if header_note:
        ws.cell(row=2, column=1, value=header_note).font = note_font
        start_row = 4
    else:
        start_row = 3

    if df is None or df.empty:
        ws.cell(row=start_row, column=1, value="No data available for this section.").font = note_font
        return

    for c_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=str(col_name))
        cell.fill = navy_fill
        cell.font = white_bold
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r_idx, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for c_idx, val in enumerate(row, start=1):
            if isinstance(val, pd.Timestamp):
                out_val = val.strftime("%Y-%m-%d")
            elif val is None or (not isinstance(val, str) and pd.isna(val)):
                out_val = "N/A"
            else:
                out_val = val.item() if hasattr(val, "item") else val
            cell = ws.cell(row=r_idx, column=c_idx, value=out_val)
            if r_idx % 2 == 0:
                cell.fill = zebra_fill
            if isinstance(out_val, float):
                cell.number_format = "#,##0.00"

    for c_idx, col_name in enumerate(df.columns, start=1):
        max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].head(100).tolist()])
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 12), 42)
    ws.freeze_panes = f"A{start_row + 1}"


# ---------------------------------------------------------------------------
# Public report builders
# ---------------------------------------------------------------------------

def generate_excel_report(
    report_type: str,
    company_name: str,
    currency_symbol: str = "$",
    date_range: Optional[Tuple[str, str]] = None,
    fin: Optional[Dict[str, Any]] = None,
    sales: Optional[Dict[str, Any]] = None,
    sales_fc: Optional[Dict[str, Any]] = None,
    profit_fc: Optional[Dict[str, Any]] = None,
    quality_report: Optional[Dict[str, Any]] = None,
    insights_result: Optional[Dict[str, Any]] = None,
    save_to_output: bool = False,
) -> Tuple[bytes, str]:
    """Generate a professionally formatted Excel report (.xlsx). Returns (bytes, filename)."""
    wb = openpyxl.Workbook()
    # Remove default blank sheet
    wb.remove(wb.active)

    period_str = f"{date_range[0]} to {date_range[1]}" if date_range else "Not dated"
    meta_df = pd.DataFrame(
        [
            {"Field": "Company / Dataset", "Value": company_name or "Unnamed Dataset"},
            {"Field": "Report Type", "Value": report_type},
            {"Field": "Analysis Period", "Value": period_str},
            {"Field": "Currency Symbol", "Value": currency_symbol},
            {"Field": "Generated At", "Value": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
            {"Field": "Important Note", "Value": "Actual metrics vs ML/statistical forecast estimates are explicitly labeled."},
        ]
    )
    _write_styled_sheet(wb, "Cover_Summary", meta_df, "Universal AI Business Analytics & Sales Prediction System")

    rt = report_type.lower()
    include_all = "complete" in rt or "bundle" in rt or "executive" in rt

    if (include_all or "financial" in rt) and fin:
        _write_styled_sheet(wb, "Financial_KPIs", fin.get("summary_df", pd.DataFrame()), "Actual vs Estimated vs Unavailable metrics")
        if not fin.get("product_pnl", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Product_PnL", fin["product_pnl"])
        if not fin.get("loss_making_products", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Loss_Making_Products", fin["loss_making_products"])
        if not fin.get("expense_breakdown", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Expense_Breakdown", fin["expense_breakdown"])

    if (include_all or "sales analysis" in rt) and sales and sales.get("available"):
        if not sales.get("monthly_sales", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Monthly_Sales", sales["monthly_sales"])
        if not sales.get("daily_sales", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Daily_Sales", sales["daily_sales"].head(500))
        if not sales.get("category_sales", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Category_Sales", sales["category_sales"])
        if not sales.get("region_sales", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Region_Sales", sales["region_sales"])
        if not sales.get("branch_sales", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Branch_Sales", sales["branch_sales"])

    if (include_all or "sales prediction" in rt) and sales_fc and sales_fc.get("available"):
        hz = sales_fc["horizons"]
        hz_df = pd.DataFrame(
            [
                {"Horizon": "Next Day (Est.)", "Predicted_Sales": hz.get("next_day")},
                {"Horizon": "Next 7 Days (Est.)", "Predicted_Sales": hz.get("next_7_days")},
                {"Horizon": "Next 30 Days (Est.)", "Predicted_Sales": hz.get("next_30_days")},
                {"Horizon": f"Next Month ({hz.get('next_month_basis', '')})", "Predicted_Sales": hz.get("next_month")},
            ]
        )
        _write_styled_sheet(wb, "Forecast_Summary", hz_df, f"Model: {sales_fc['best_model_name']} | ESTIMATE ONLY")
        _write_styled_sheet(wb, "Model_Comparison", sales_fc.get("model_comparison", pd.DataFrame()))
        _write_styled_sheet(wb, "Forecast_Schedule", sales_fc.get("forecast_df", pd.DataFrame()))

    if (include_all or "profit" in rt) and profit_fc:
        if profit_fc.get("available"):
            pf_summary = pd.DataFrame(
                [
                    {"Metric": "Expected Revenue (Est.)", "Value": profit_fc["expected_revenue"]},
                    {"Metric": "Expected COGS (Est.)", "Value": profit_fc["expected_cogs"]},
                    {"Metric": "Expected Gross Profit (Est.)", "Value": profit_fc["expected_gross_profit"]},
                    {"Metric": "Expected Operating Expenses (Est.)", "Value": profit_fc["expected_operating_expenses"]},
                    {"Metric": "Expected Operating Profit (Est.)", "Value": profit_fc["expected_operating_profit"]},
                    {"Metric": "Estimated Margin (%)", "Value": profit_fc["estimated_profit_margin_pct"]},
                    {"Metric": "Expected Status", "Value": profit_fc["expected_status"]},
                    {"Metric": "Risk Rating", "Value": profit_fc["overall_risk"]},
                ]
            )
            _write_styled_sheet(wb, "Profit_Forecast_KPIs", pf_summary, f"Horizon: {profit_fc['horizon_days']} days | ESTIMATE")
            _write_styled_sheet(wb, "Profit_Projection_Table", profit_fc.get("projection_df", pd.DataFrame()))
        else:
            _write_styled_sheet(wb, "Profit_Forecast_Status", pd.DataFrame([{"Status": "Unavailable", "Reason": profit_fc.get("reason", "")}]))

    if (include_all or "quality" in rt) and quality_report:
        issues_df = pd.DataFrame(quality_report.get("issues", []))
        _write_styled_sheet(wb, "Quality_Issues", issues_df, f"Data Quality Score: {quality_report.get('quality_score', 'N/A')}/100")
        if not quality_report.get("missing_table", pd.DataFrame()).empty:
            _write_styled_sheet(wb, "Missing_Values", quality_report["missing_table"])

    if insights_result and insights_result.get("insights"):
        _write_styled_sheet(wb, "AI_Business_Insights", pd.DataFrame(insights_result["insights"]), "Rule-based insights backed by computed metrics")

    buf = io.BytesIO()
    wb.save(buf)
    data = buf.getvalue()

    filename = f"{sanitize_filename(company_name)}_{sanitize_filename(report_type)}_{datetime.now().strftime('%Y%m%d')}.xlsx"
    if save_to_output:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, filename), "wb") as f:
            f.write(data)
    return data, filename


def generate_pdf_report(
    report_type: str,
    company_name: str,
    currency_symbol: str = "$",
    date_range: Optional[Tuple[str, str]] = None,
    fin: Optional[Dict[str, Any]] = None,
    sales: Optional[Dict[str, Any]] = None,
    sales_fc: Optional[Dict[str, Any]] = None,
    profit_fc: Optional[Dict[str, Any]] = None,
    quality_report: Optional[Dict[str, Any]] = None,
    insights_result: Optional[Dict[str, Any]] = None,
    save_to_output: bool = False,
) -> Tuple[bytes, str]:
    """Generate a clean executive PDF report without external dependencies. Returns (bytes, filename)."""
    period_str = f"{date_range[0]} to {date_range[1]}" if date_range else "Period not specified"
    pdf = _SimplePDFBuilder(
        title=report_type,
        subtitle=f"Business: {company_name or 'Dataset'}  |  Period: {period_str}  |  Currency: {currency_symbol}",
    )
    rt = report_type.lower()
    include_all = "complete" in rt or "executive" in rt

    if (include_all or "financial" in rt) and fin:
        m = fin.get("metrics", {})
        pdf.add_section("Financial Performance Summary (Actual / Verified)")
        cards = [
            ("Total Revenue", format_currency(m.get("total_revenue", {}).get("value"), currency_symbol), m.get("total_revenue", {}).get("status", "").upper()),
            ("Total COGS", format_currency(m.get("total_cogs", {}).get("value"), currency_symbol), m.get("total_cogs", {}).get("status", "").upper()),
            ("Gross Profit", format_currency(m.get("gross_profit", {}).get("value"), currency_symbol), m.get("gross_profit", {}).get("status", "").upper()),
            ("Operating Expenses", format_currency(m.get("operating_expenses", {}).get("value"), currency_symbol), m.get("operating_expenses", {}).get("status", "").upper()),
            ("Operating Profit", format_currency(m.get("operating_profit", {}).get("value"), currency_symbol), m.get("operating_profit", {}).get("status", "").upper()),
            ("Profit Margin", format_percent(m.get("profit_margin_pct", {}).get("value")), m.get("profit_margin_pct", {}).get("basis", "")[:22]),
        ]
        pdf.add_kpi_cards(cards)
        bars = []
        for lbl, key in [("Revenue", "total_revenue"), ("COGS", "total_cogs"), ("Gross Profit", "gross_profit"), ("Operating Exp", "operating_expenses"), ("Operating Profit", "operating_profit")]:
            val = m.get(key, {}).get("value")
            if val is not None:
                bars.append((lbl, float(val)))
        if bars:
            pdf.add_bar_visual("Financial Bridge Overview", bars, value_prefix="")
        if not fin.get("product_pnl", pd.DataFrame()).empty:
            pdf.add_section("Top Products Performance")
            pdf.add_table(fin["product_pnl"].head(12))
        if not fin.get("loss_making_products", pd.DataFrame()).empty:
            pdf.add_section("Loss-Making Products Alert")
            pdf.add_table(fin["loss_making_products"].head(10))
        pdf.add_paragraph(fin.get("net_profit_note", ""), size=8.0, color=(0.45, 0.50, 0.58))

    if (include_all or "sales analysis" in rt) and sales and sales.get("available"):
        pdf.add_section("Sales Trend & Channel Performance")
        pi = sales.get("period_insights", {})
        if pi.get("best_month"):
            pdf.add_paragraph(
                f"Best Month: {pi['best_month']['period']} ({format_currency(pi['best_month']['revenue'], currency_symbol)}) | "
                f"Weakest Month: {pi['worst_month']['period']} ({format_currency(pi['worst_month']['revenue'], currency_symbol)}) | "
                f"Trend Direction: {str(sales.get('trend_direction', 'N/A')).title()}."
            )
        if not sales.get("monthly_sales", pd.DataFrame()).empty:
            m_bars = [(r["Period"].strftime("%Y-%m"), float(r["Revenue"])) for _, r in sales["monthly_sales"].tail(10).iterrows()]
            pdf.add_bar_visual("Recent Monthly Revenue", m_bars, value_prefix="")
        if not sales.get("category_sales", pd.DataFrame()).empty:
            pdf.add_section("Category-Wise Sales")
            pdf.add_table(sales["category_sales"].head(10))
        if not sales.get("region_sales", pd.DataFrame()).empty:
            pdf.add_section("Region-Wise Sales")
            pdf.add_table(sales["region_sales"].head(10))

    if (include_all or "sales prediction" in rt) and sales_fc:
        pdf.add_section("Sales Prediction Summary (ESTIMATE - NOT GUARANTEED)")
        if sales_fc.get("available"):
            hz = sales_fc["horizons"]
            pdf.add_kpi_cards(
                [
                    ("Next Day Forecast", format_currency(hz.get("next_day"), currency_symbol), "ESTIMATE"),
                    ("Next 7 Days Forecast", format_currency(hz.get("next_7_days"), currency_symbol), "ESTIMATE"),
                    ("Next 30 Days Forecast", format_currency(hz.get("next_30_days"), currency_symbol), "ESTIMATE"),
                ]
            )
            pdf.add_paragraph(
                f"Selected Model: {sales_fc['best_model_name']} | Holdout WAPE: {format_percent(sales_fc['best_metrics'].get('wape'))} | "
                f"MAE: {sales_fc['best_metrics'].get('mae')} | RMSE: {sales_fc['best_metrics'].get('rmse')} | Reliability: {sales_fc['reliability']}."
            )
            pdf.add_table(sales_fc.get("model_comparison", pd.DataFrame()))
            pdf.add_table(sales_fc.get("forecast_df", pd.DataFrame()), max_rows=15)
            for lim in sales_fc.get("limitations", []):
                pdf.add_paragraph(f"* {lim}", size=8.0, color=(0.40, 0.45, 0.55))
        else:
            pdf.add_paragraph(f"Sales forecast unavailable: {sales_fc.get('reason', 'Not yet run.')}")

    if (include_all or "profit" in rt) and profit_fc:
        pdf.add_section("Profit & Loss Forecast (ESTIMATE)")
        if profit_fc.get("available"):
            pdf.add_kpi_cards(
                [
                    ("Expected Revenue", format_currency(profit_fc["expected_revenue"], currency_symbol), "ESTIMATE"),
                    ("Expected COGS", format_currency(profit_fc["expected_cogs"], currency_symbol), "ESTIMATE"),
                    ("Expected Op. Profit", format_currency(profit_fc["expected_operating_profit"], currency_symbol) if profit_fc["expected_operating_profit"] is not None else "N/A", profit_fc["expected_status"].upper()),
                ]
            )
            pdf.add_paragraph(f"Profit Basis: {profit_fc['profit_basis']} | Risk Level: {profit_fc['overall_risk']} | Est. Margin: {format_percent(profit_fc['estimated_profit_margin_pct'])}.")
            for ind in profit_fc.get("risk_indicators", []):
                pdf.add_paragraph(f"* [{ind['level']}] {ind['indicator']}: {ind['detail']}", size=8.5)
        else:
            pdf.add_paragraph(f"Profit forecast unavailable: {profit_fc.get('reason', '')}")

    if (include_all or "quality" in rt) and quality_report:
        pdf.add_section("Data Quality Audit Report")
        pdf.add_kpi_cards(
            [
                ("Quality Score", f"{quality_report['quality_score']}/100", "PRE-CLEAN AUDIT"),
                ("Duplicate Rows", f"{quality_report['duplicate_count']:,}", "CHECK"),
                ("Invalid Dates", f"{quality_report['invalid_dates']:,}", "CHECK"),
            ]
        )
        if quality_report.get("issues"):
            pdf.add_table(pd.DataFrame(quality_report["issues"])[["category", "severity", "count", "details"]], max_rows=12)

    if insights_result and insights_result.get("insights"):
        pdf.add_section("Key Business Insights & Recommendations")
        for ins in insights_result["insights"][:8]:
            pdf.add_paragraph(f"[{ins['priority']}] {ins['title']}: {ins['finding']} Action: {ins['recommendation']}", size=8.5)

    # Global data limitations footer note
    pdf.add_section("Data Limitations & Methodology")
    pdf.add_paragraph(
        "All actual KPIs are derived strictly from the uploaded dataset and confirmed column mappings. "
        "No financial values are fabricated when cost or expense data is absent. Machine learning forecasts "
        "use chronological validation only (never random shuffling) and represent statistical estimates subject to market uncertainty.",
        size=8.0,
        color=(0.40, 0.45, 0.55),
    )

    data = pdf.build()
    filename = f"{sanitize_filename(company_name)}_{sanitize_filename(report_type)}_{datetime.now().strftime('%Y%m%d')}.pdf"
    if save_to_output:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, filename), "wb") as f:
            f.write(data)
    return data, filename
