"""Universal AI Business Analytics & Sales Prediction System — Streamlit Dashboard."""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

# Ensure local modules resolve cleanly regardless of launch cwd
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Load .env safely if python-dotenv is installed
try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(ROOT_DIR, ".env"))
except ImportError:
    pass

from database.db import AnalyticsDB
from modules.business_insights import answer_business_question, generate_business_insights
from modules.chart_generator import (
    chart_actual_vs_predicted_sales,
    chart_branch_performance,
    chart_category_performance,
    chart_daily_sales_trend,
    chart_expense_category_pie,
    chart_model_comparison,
    chart_monthly_sales_trend,
    chart_product_revenue_pie,
    chart_profit_and_loss,
    chart_profit_forecast_waterfall,
    chart_regional_sales,
    chart_revenue_vs_expenses_profit,
    chart_sales_growth,
)
from modules.data_cleaner import audit_data_quality, clean_dataset
from modules.data_loader import get_excel_sheet_names, inspect_dataset, load_dataset
from modules.data_mapper import (
    CANONICAL_FIELDS,
    auto_detect_mapping,
    detect_ambiguities,
    detect_cost_basis,
    explain_missing_capabilities,
)
from modules.financial_analyzer import analyze_financials
from modules.profit_predictor import predict_profit_and_loss
from modules.report_generator import generate_excel_report, generate_pdf_report
from modules.sales_analyzer import analyze_sales
from modules.sales_predictor import forecast_top_products, train_and_forecast_sales
from utils.validators import (
    format_currency,
    format_number,
    format_percent,
    get_currency_symbol,
    validate_column_mapping,
)

# ---------------------------------------------------------------------------
# Page Config & Modern Business Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Universal AI Business Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1380px; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%); }
    [data-testid="stSidebar"] * { color: #E2E8F0; }
    [data-testid="stSidebar"] .stRadio label { padding: 0.25rem 0.4rem; border-radius: 6px; font-size: 0.92rem; }
    [data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,0.08); }
    [data-testid="stSidebar"] .stSelectbox div, [data-testid="stSidebar"] input { color: #0F172A !important; }
    .hero-banner {
        background: linear-gradient(125deg, #1E3A8A 0%, #0F172A 65%, #0D9488 100%);
        color: #FFFFFF; padding: 1.35rem 1.7rem; border-radius: 14px; margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 { margin: 0 0 0.3rem 0; font-size: 1.65rem; font-weight: 700; color: #FFFFFF; }
    .hero-banner p { margin: 0; font-size: 0.95rem; color: #DBEAFE; }
    .kpi-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 4px solid #1E3A8A;
        border-radius: 12px; padding: 0.95rem 1.05rem; margin-bottom: 0.8rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04); height: 100%;
    }
    .kpi-card.profit { border-top-color: #059669; }
    .kpi-card.loss { border-top-color: #DC2626; }
    .kpi-card.muted { border-top-color: #94A3B8; background: #F8FAFC; }
    .kpi-card.estimate { border-top-color: #0D9488; }
    .kpi-label { font-size: 0.78rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.3rem; }
    .kpi-value { font-size: 1.48rem; font-weight: 700; color: #0F172A; line-height: 1.2; margin-bottom: 0.3rem; }
    .kpi-badge { display: inline-block; font-size: 0.68rem; font-weight: 700; padding: 0.14rem 0.45rem; border-radius: 999px; letter-spacing: 0.03em; }
    .badge-actual { background: #DCFCE7; color: #166534; }
    .badge-estimated { background: #CCFBF1; color: #115E59; }
    .badge-predicted { background: #E0F2FE; color: #075985; }
    .badge-unavailable { background: #F1F5F9; color: #64748B; }
    .kpi-note { font-size: 0.74rem; color: #64748B; margin-top: 0.3rem; line-height: 1.3; }
    .insight-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 5px solid #1E3A8A;
        border-radius: 10px; padding: 0.9rem 1.1rem; margin-bottom: 0.7rem;
    }
    .insight-card.High { border-left-color: #DC2626; background: #FEF2F2; }
    .insight-card.Medium { border-left-color: #D97706; background: #FFFBEB; }
    .insight-card.Opportunity { border-left-color: #059669; background: #ECFDF5; }
    .section-note { font-size: 0.85rem; color: #475569; margin-bottom: 0.7rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DATA_DIR = os.path.join(ROOT_DIR, "data")

SAMPLE_FILES = {
    "Retail Chain (CSV — Multi-Branch & Expenses)": os.path.join(DATA_DIR, "retail_chain_sales.csv"),
    "Restaurant Business (XLSX — Multi-Sheet Workbook)": os.path.join(DATA_DIR, "restaurant_operations.xlsx"),
    "E-Commerce Global (CSV — Formatting & Quality Issues)": os.path.join(DATA_DIR, "ecommerce_global.csv"),
    "Service Company (CSV — Revenue Only, No Costs)": os.path.join(DATA_DIR, "service_revenue_only.csv"),
}

NAV_PAGES = [
    "Home Dashboard",
    "Upload Dataset",
    "Data Understanding",
    "Data Cleaning",
    "Financial Analysis",
    "Sales Analysis",
    "Sales Prediction",
    "Profit and Loss Prediction",
    "AI Business Insights",
    "AI Business Chatbot",
    "Download Reports",
]


# ---------------------------------------------------------------------------
# Session State Management & Helpers
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "raw_df": None,
        "working_df": None,
        "dataset_meta": {},
        "company_name": "My Business",
        "industry": "General",
        "inspection": None,
        "detection": None,
        "mapping": {f: None for f in CANONICAL_FIELDS},
        "mapping_confirmed": False,
        "fin_options": {
            "cogs_is_unit_cost": False,
            "revenue_includes_tax": True,
            "subtract_tax_for_net": False,
            "revenue_net_of_discount": True,
            "revenue_net_of_returns": True,
        },
        "ext_expense_df": None,
        "ext_expense_mapping": None,
        "quality_report": None,
        "cleaning_log": [],
        "fin_result": None,
        "sales_result": None,
        "sales_fc": None,
        "product_fc": None,
        "profit_fc": None,
        "insights_result": None,
        "currency_symbol": os.getenv("DEFAULT_CURRENCY", "$"),
        "chat_history": [],
        "db_dataset_id": None,
        "db_enabled": True,
        "nav_page": "Home Dashboard",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _get_db() -> AnalyticsDB:
    if "db_instance" not in st.session_state:
        st.session_state["db_instance"] = AnalyticsDB()
    return st.session_state["db_instance"]


def _run_core_analyses() -> None:
    """Recompute inspection, quality audit, financial, sales, and rule-based insights."""
    df = st.session_state["working_df"]
    if df is None:
        return
    mapping = st.session_state["mapping"]
    st.session_state["quality_report"] = audit_data_quality(df, mapping)
    fin_res = analyze_financials(
        df,
        mapping,
        options=st.session_state["fin_options"],
        external_expenses_df=st.session_state["ext_expense_df"],
        external_expense_mapping=st.session_state["ext_expense_mapping"],
    )
    sales_res = analyze_sales(
        df,
        mapping,
        cogs_is_unit_cost=bool(st.session_state["fin_options"].get("cogs_is_unit_cost", False)),
    )
    st.session_state["fin_result"] = fin_res
    st.session_state["sales_result"] = sales_res

    # Auto-set single detected currency symbol safely
    currencies = fin_res.get("currencies", [])
    if len(currencies) == 1:
        st.session_state["currency_symbol"] = get_currency_symbol(currencies[0], st.session_state["currency_symbol"])

    st.session_state["insights_result"] = generate_business_insights(
        fin_res,
        sales_res,
        st.session_state["sales_fc"],
        st.session_state["profit_fc"],
        st.session_state["quality_report"],
        st.session_state["currency_symbol"],
    )

    # Persist aggregated summary to SQLite if enabled
    if st.session_state.get("db_enabled") and st.session_state.get("db_dataset_id"):
        db = _get_db()
        db.save_column_mapping(
            st.session_state["db_dataset_id"],
            mapping,
            confirmed=bool(st.session_state.get("mapping_confirmed")),
        )
        m = fin_res.get("metrics", {})
        db.save_analysis(
            st.session_state["db_dataset_id"],
            "financial_sales",
            {
                "revenue": m.get("total_revenue", {}).get("value"),
                "gross_profit": m.get("gross_profit", {}).get("value"),
                "operating_profit": m.get("operating_profit", {}).get("value"),
                "orders": m.get("total_orders", {}).get("value"),
            },
        )


def _ingest_new_dataframe(
    df: pd.DataFrame,
    meta: Dict[str, Any],
    company_name: str,
    industry: str,
    ext_exp_df: Optional[pd.DataFrame] = None,
    ext_exp_map: Optional[Dict[str, Optional[str]]] = None,
) -> None:
    st.session_state["raw_df"] = df.copy()
    st.session_state["working_df"] = df.copy()
    st.session_state["dataset_meta"] = meta
    st.session_state["company_name"] = company_name
    st.session_state["industry"] = industry
    st.session_state["ext_expense_df"] = ext_exp_df
    st.session_state["ext_expense_mapping"] = ext_exp_map
    st.session_state["cleaning_log"] = []
    st.session_state["sales_fc"] = None
    st.session_state["product_fc"] = None
    st.session_state["profit_fc"] = None
    st.session_state["chat_history"] = []

    insp = inspect_dataset(df)
    det = auto_detect_mapping(df)
    st.session_state["inspection"] = insp
    st.session_state["detection"] = det
    st.session_state["mapping"] = dict(det["mapping"])
    st.session_state["mapping_confirmed"] = len(det["ambiguities"]) == 0

    # Auto-detect whether COGS looks like unit cost
    cost_basis = detect_cost_basis(df, det["mapping"])
    st.session_state["fin_options"]["cogs_is_unit_cost"] = cost_basis == "unit_cost"

    # Set currency symbol from dataset if single currency detected
    if len(insp["detected_currencies"]) == 1:
        st.session_state["currency_symbol"] = get_currency_symbol(insp["detected_currencies"][0], "$")

    # Register metadata in SQLite (no raw rows stored!)
    if st.session_state.get("db_enabled"):
        db = _get_db()
        ds_id, _ = db.register_dataset(
            name=company_name,
            file_name=meta.get("file_name", "uploaded"),
            row_count=len(df),
            col_count=len(df.columns),
            industry=industry,
            currency=(insp["detected_currencies"][0] if insp["detected_currencies"] else "USD"),
            notes=f"Sheet: {meta.get('sheet_name') or 'N/A'}",
        )
        st.session_state["db_dataset_id"] = ds_id

    _run_core_analyses()


def _render_kpi(label: str, value_str: str, status: str = "actual", note: str = "", card_style: str = "") -> None:
    st_low = (status or "unavailable").lower()
    badge_cls = {
        "actual": "badge-actual",
        "estimated": "badge-estimated",
        "predicted": "badge-predicted",
        "unavailable": "badge-unavailable",
    }.get(st_low, "badge-unavailable")
    cls = card_style or ("muted" if st_low == "unavailable" else "")
    st.markdown(
        f"""
        <div class="kpi-card {cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value_str}</div>
            <span class="kpi-badge {badge_cls}">{st_low.upper()}</span>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_chart_or_reason(fig, reason: Optional[str]) -> None:
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"ℹ️ Chart hidden: {reason or 'Required data is not available.'}")


def _require_dataset() -> bool:
    if st.session_state["working_df"] is None:
        st.warning("No dataset is currently loaded. Please go to **Upload Dataset** to upload a CSV/Excel file or load one of the sample industry datasets.")
        if st.button("Go to Upload Dataset", type="primary"):
            st.session_state["nav_page"] = "Upload Dataset"
            st.rerun()
        return False
    return True


def _try_auto_load_external_expenses(raw_source: Any, filename: str, sheet_names: list, active_sheet: str):
    """For multi-sheet Excel workbooks, detect if another sheet contains operating expenses."""
    exp_candidates = [s for s in sheet_names if s != active_sheet and any(k in s.lower() for k in ("expense", "opex", "overhead", "cost"))]
    if not exp_candidates:
        return None, None, None
    exp_sheet = exp_candidates[0]
    exp_df, _, err = load_dataset(raw_source, filename, sheet_name=exp_sheet)
    if err or exp_df is None or exp_df.empty:
        return None, None, None
    amt_col = next((c for c in exp_df.columns if any(k in c.lower() for k in ("amount", "expense", "cost", "total", "value"))), None)
    cat_col = next((c for c in exp_df.columns if any(k in c.lower() for k in ("category", "type", "name", "description", "head"))), None)
    date_col = next((c for c in exp_df.columns if any(k in c.lower() for k in ("date", "month", "period"))), None)
    if amt_col:
        return exp_df, {"amount": amt_col, "category": cat_col, "date": date_col}, exp_sheet
    return None, None, None


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------

_init_state()

with st.sidebar:
    st.markdown("### 📊 Universal AI Analytics")
    st.caption("Industry-agnostic BI & ML Sales Forecasting")
    st.divider()

    selected_page = st.radio(
        "Navigation",
        NAV_PAGES,
        index=NAV_PAGES.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in NAV_PAGES else 0,
        label_visibility="collapsed",
    )
    st.session_state["nav_page"] = selected_page

    st.divider()
    if st.session_state["working_df"] is not None:
        meta = st.session_state["dataset_meta"]
        st.markdown(f"**Active Dataset:** `{st.session_state['company_name']}`")
        st.caption(f"Industry: {st.session_state['industry']} | Rows: {len(st.session_state['working_df']):,}")
        if meta.get("sheet_name"):
            st.caption(f"Sheet: {meta['sheet_name']}")
        if st.session_state["ext_expense_df"] is not None:
            st.caption("✓ Separate Expense Sheet linked")
        st.session_state["currency_symbol"] = st.selectbox(
            "Display Currency Symbol",
            ["$", "₹", "€", "£", "¥", "CA$", "A$", "AED ", "S$"],
            index=["$", "₹", "€", "£", "¥", "CA$", "A$", "AED ", "S$"].index(st.session_state["currency_symbol"])
            if st.session_state["currency_symbol"] in ["$", "₹", "€", "£", "¥", "CA$", "A$", "AED ", "S$"]
            else 0,
        )
    else:
        st.caption("No dataset loaded yet.")

    st.session_state["db_enabled"] = st.checkbox(
        "Save metadata history (SQLite)",
        value=st.session_state["db_enabled"],
        help="Stores ONLY dataset metadata, mappings, aggregated KPIs, model metrics, and predictions — never raw transaction rows.",
    )
    if st.session_state["db_enabled"]:
        st.caption("🔒 Privacy: Raw rows are NOT saved to SQLite.")


sym = st.session_state["currency_symbol"]
page = st.session_state["nav_page"]

# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------

if page == "Home Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Universal AI Business Analytics &amp; Sales Prediction System</h1>
            <p>Upload sales, revenue, expense, and transaction data from ANY industry — get automatic schema detection,
            verified financial P&amp;L, interactive Plotly charts, chronological ML forecasts, and actionable insights.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["working_df"] is None:
        st.subheader("Get Started in Seconds")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown(
                """
                **Supported Businesses:** Retail, Restaurants, E-Commerce, Manufacturing, Healthcare, Supermarkets, Services, and more.

                **Workflow:**
                1. **Upload Dataset** (CSV, XLSX, or XLS — including multi-sheet workbooks)
                2. **Data Understanding** (auto-detect & confirm column mappings and ambiguities)
                3. **Data Cleaning** (inspect quality score before approving changes)
                4. **Financial & Sales Analysis** (verified metrics & interactive charts)
                5. **ML Sales & P&L Prediction** (chronological validation vs baseline)
                6. **AI Insights, Chatbot & Downloads** (PDF & Excel executive reports)
                """
            )
            if st.button("📤 Go to Upload Dataset", type="primary"):
                st.session_state["nav_page"] = "Upload Dataset"
                st.rerun()
        with c2:
            st.markdown("**Or launch a multi-industry sample dataset immediately:**")
            for label, path in SAMPLE_FILES.items():
                if os.path.exists(path):
                    if st.button(f"Load: {label}", use_container_width=True):
                        ext = os.path.splitext(path)[1].lower()
                        sheet_to_use = 0
                        ext_df, ext_map = None, None
                        if ext != ".csv":
                            sheets, _ = get_excel_sheet_names(path, path)
                            sheet_to_use = sheets[0] if sheets else 0
                            ext_df, ext_map, _ = _try_auto_load_external_expenses(path, path, sheets, sheet_to_use)
                        df, meta, err = load_dataset(path, path, sheet_name=sheet_to_use)
                        if err:
                            st.error(err)
                        else:
                            comp_name = label.split(" (")[0]
                            _ingest_new_dataframe(df, meta, comp_name, comp_name, ext_df, ext_map)
                            st.success(f"Loaded {comp_name} ({len(df):,} rows)!")
                            st.rerun()
        # Show SQLite history summary if present
        ds_hist = _get_db().list_datasets(limit=5)
        if ds_hist:
            st.divider()
            st.subheader("Recent Saved Analysis Sessions (Metadata Only)")
            st.dataframe(pd.DataFrame(ds_hist)[["id", "name", "industry", "row_count", "col_count", "currency", "created_at"]], use_container_width=True, hide_index=True)
    else:
        fin = st.session_state["fin_result"]
        sales = st.session_state["sales_result"]
        det = st.session_state["detection"]
        m = fin["metrics"]

        if det and det.get("ambiguities") and not st.session_state["mapping_confirmed"]:
            st.warning(
                f"⚠️ {len(det['ambiguities'])} ambiguous column mapping(s) detected. "
                "Please visit **Data Understanding** to confirm your revenue/cost columns for maximum accuracy."
            )
        for w in fin.get("warnings", []):
            st.warning(f"⚠️ {w}")

        # KPI Cards row
        k1, k2, k3 = st.columns(3)
        k4, k5, k6 = st.columns(3)
        with k1:
            _render_kpi("Total Revenue", format_currency(m["total_revenue"]["value"], sym), m["total_revenue"]["status"], m["total_revenue"]["note"])
        with k2:
            exp_val = m["operating_expenses"]["value"]
            exp_note = m["operating_expenses"]["note"]
            if exp_val is None and m["total_cogs"]["value"] is not None:
                _render_kpi("Total COGS (OpEx N/A)", format_currency(m["total_cogs"]["value"], sym), m["total_cogs"]["status"], "Operating Expenses unavailable; showing direct COGS.")
            else:
                _render_kpi("Total Operating Expenses", format_currency(exp_val, sym), m["operating_expenses"]["status"], exp_note)
        with k3:
            gp_v = m["gross_profit"]["value"]
            _render_kpi("Gross Profit", format_currency(gp_v, sym), m["gross_profit"]["status"], m["gross_profit"]["note"], "profit" if (gp_v is not None and gp_v >= 0) else ("loss" if gp_v is not None else "muted"))
        with k4:
            op_v = m["operating_profit"]["value"]
            _render_kpi("Operating Profit", format_currency(op_v, sym), m["operating_profit"]["status"], m["operating_profit"]["note"], "profit" if (op_v is not None and op_v >= 0) else ("loss" if op_v is not None else "muted"))
        with k5:
            _render_kpi("Profit Margin", format_percent(m["profit_margin_pct"]["value"]), m["profit_margin_pct"]["status"], m["profit_margin_pct"].get("basis", ""))
        with k6:
            _render_kpi("Total Orders", format_number(m["total_orders"]["value"]), m["total_orders"]["status"], m["total_orders"]["note"])

        st.divider()
        c_left, c_right = st.columns(2)
        with c_left:
            fig, rsn = chart_revenue_vs_expenses_profit(fin, sym)
            _render_chart_or_reason(fig, rsn)
        with c_right:
            fig, rsn = chart_monthly_sales_trend(sales, sym)
            if fig is None:
                fig, rsn = chart_daily_sales_trend(sales, sym)
            _render_chart_or_reason(fig, rsn)

        c_l2, c_r2 = st.columns(2)
        with c_l2:
            fig, rsn = chart_product_revenue_pie(fin, sym)
            _render_chart_or_reason(fig, rsn)
        with c_r2:
            fig, rsn = chart_category_performance(sales, sym)
            if fig is None:
                fig, rsn = chart_expense_category_pie(fin, sym)
            _render_chart_or_reason(fig, rsn)

        if st.session_state["sales_fc"] and st.session_state["sales_fc"].get("available"):
            st.divider()
            fig, rsn = chart_actual_vs_predicted_sales(st.session_state["sales_fc"], sym)
            _render_chart_or_reason(fig, rsn)

# ---------------------------------------------------------------------------
# PAGE 2: UPLOAD DATASET
# ---------------------------------------------------------------------------

elif page == "Upload Dataset":
    st.title("📤 Upload Business Dataset")
    st.write("Upload transaction, sales, revenue, or expense data from **any industry** in CSV, XLSX, or XLS format.")

    tab_up, tab_sample = st.tabs(["Upload Your File", "Load Sample Industry Dataset"])

    with tab_up:
        c1, c2 = st.columns(2)
        company_in = c1.text_input("Company / Dataset Name (optional)", value=st.session_state["company_name"] if st.session_state["working_df"] is not None else "")
        industry_in = c2.selectbox(
            "Business Industry",
            ["General", "Retail", "Restaurant / Hospitality", "E-Commerce", "Manufacturing", "Healthcare", "Supermarket / Grocery", "Professional Services", "SaaS / Technology", "Other"],
        )

        uploaded = st.file_uploader("Choose a CSV, XLSX, or XLS file", type=["csv", "xlsx", "xls"])
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            fname = uploaded.name
            ext = os.path.splitext(fname.lower())[1]
            selected_sheet: Any = 0
            available_sheets: list = []

            if ext in {".xlsx", ".xls"}:
                available_sheets, sheet_err = get_excel_sheet_names(raw_bytes, fname)
                if sheet_err:
                    st.error(sheet_err)
                    st.stop()
                if len(available_sheets) > 1:
                    selected_sheet = st.selectbox("Select Primary Sales / Transaction Sheet", available_sheets)
                else:
                    selected_sheet = available_sheets[0] if available_sheets else 0

            link_exp = False
            exp_sheet_choice = None
            if len(available_sheets) > 1:
                other_sheets = [s for s in available_sheets if s != selected_sheet]
                link_exp = st.checkbox("Link a separate Operating Expenses sheet from this workbook?")
                if link_exp:
                    exp_sheet_choice = st.selectbox("Select Expenses Sheet", other_sheets)

            if st.button("Load & Inspect Dataset", type="primary"):
                df, meta, err = load_dataset(raw_bytes, fname, sheet_name=selected_sheet)
                if err:
                    st.error(err)
                else:
                    ext_df, ext_map = None, None
                    if link_exp and exp_sheet_choice:
                        cand_df, _, e_err = load_dataset(raw_bytes, fname, sheet_name=exp_sheet_choice)
                        if not e_err and cand_df is not None:
                            amt_c = next((c for c in cand_df.columns if any(k in c.lower() for k in ("amount", "expense", "cost", "total", "value"))), cand_df.columns[-1])
                            cat_c = next((c for c in cand_df.columns if any(k in c.lower() for k in ("category", "type", "name", "description"))), None)
                            dt_c = next((c for c in cand_df.columns if any(k in c.lower() for k in ("date", "month", "period"))), None)
                            ext_df = cand_df
                            ext_map = {"amount": amt_c, "category": cat_c, "date": dt_c}
                    _ingest_new_dataframe(
                        df,
                        meta,
                        company_in.strip() or os.path.splitext(fname)[0],
                        industry_in,
                        ext_df,
                        ext_map,
                    )
                    st.success(f"Successfully loaded **{fname}** ({len(df):,} rows × {len(df.columns)} columns).")

    with tab_sample:
        st.info("These sample datasets are strictly for testing and demonstrating multi-industry compatibility.")
        for label, path in SAMPLE_FILES.items():
            col_a, col_b = st.columns([3, 1])
            col_a.markdown(f"**{label}**  \n`{os.path.basename(path)}`")
            if col_b.button("Load Sample", key=f"btn_{os.path.basename(path)}", use_container_width=True):
                if not os.path.exists(path):
                    st.error(f"Sample file not found: {path}")
                else:
                    ext = os.path.splitext(path)[1].lower()
                    sheet_use = 0
                    ext_df, ext_map, exp_sheet = None, None, None
                    if ext != ".csv":
                        sheets, _ = get_excel_sheet_names(path, path)
                        sheet_use = sheets[0] if sheets else 0
                        ext_df, ext_map, exp_sheet = _try_auto_load_external_expenses(path, path, sheets, sheet_use)
                    df, meta, err = load_dataset(path, path, sheet_name=sheet_use)
                    if err:
                        st.error(err)
                    else:
                        comp = label.split(" (")[0]
                        _ingest_new_dataframe(df, meta, comp, comp, ext_df, ext_map)
                        extra_msg = f" + linked expense sheet '{exp_sheet}'" if exp_sheet else ""
                        st.success(f"Loaded **{comp}** ({len(df):,} rows){extra_msg}!")

    if st.session_state["working_df"] is not None:
        st.divider()
        st.subheader("Uploaded Dataset Preview")
        insp = st.session_state["inspection"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rows", f"{insp['rows']:,}")
        c2.metric("Columns", f"{insp['columns']:,}")
        c3.metric("Missing Cells", f"{insp['missing_total']:,}")
        c4.metric("Duplicates", f"{insp['duplicate_rows']:,}")
        c5.metric("Memory", f"{insp['memory_kb']} KB")
        st.dataframe(st.session_state["working_df"].head(25), use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 3: DATA UNDERSTANDING & COLUMN MAPPING
# ---------------------------------------------------------------------------

elif page == "Data Understanding":
    st.title("🔍 Data Understanding & Column Mapping")
    if _require_dataset():
        df = st.session_state["working_df"]
        insp = st.session_state["inspection"] or inspect_dataset(df)
        det = st.session_state["detection"] or auto_detect_mapping(df)

        st.subheader("1. Automatic Dataset Inspection")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Date Columns Detected", len(insp["date_columns"]))
        c2.metric("Numeric Columns", len(insp["numeric_columns"]))
        c3.metric("Categorical Columns", len(insp["categorical_columns"]))
        c4.metric("Detected Currencies", ", ".join(insp["detected_currencies"]) or "None explicit")

        if insp["numeric_like_text_columns"]:
            st.info(f"Formatted numeric text columns detected (will be safely parsed): `{', '.join(insp['numeric_like_text_columns'])}`")

        st.dataframe(insp["profile_df"], use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("2. Confirm & Edit Column Mappings")

        # Ambiguity alerts (never assume ambiguous column!)
        ambs = detect_ambiguities(det["candidates"], st.session_state["mapping"])
        if ambs:
            st.warning("**⚠️ Ambiguous Columns Require Your Confirmation:**")
            for a in ambs:
                st.markdown(f"- {a['message']}")

        options_list = ["— Not Mapped —"] + list(df.columns)
        current_map = dict(st.session_state["mapping"])

        with st.form("mapping_form"):
            new_map: Dict[str, Optional[str]] = {}
            cols_ui = st.columns(2)
            field_items = list(CANONICAL_FIELDS.items())
            for idx, (field, spec) in enumerate(field_items):
                target_ui = cols_ui[idx % 2]
                cur_col = current_map.get(field)
                default_idx = options_list.index(cur_col) if (cur_col in options_list) else 0
                conf = det["confidence"].get(field, 0.0)
                conf_tag = f" ({int(conf*100)}% match)" if (conf > 0 and cur_col == det["mapping"].get(field)) else ""
                choice = target_ui.selectbox(
                    f"{spec['label']}{conf_tag}",
                    options_list,
                    index=default_idx,
                    help=spec["description"],
                    key=f"map_{field}",
                )
                new_map[field] = None if choice == "— Not Mapped —" else choice

            st.markdown("#### Accounting Meaning Confirmations (Avoid Double-Counting & Misstatements)")
            ac1, ac2, ac3 = st.columns(3)
            cogs_unit = ac1.checkbox(
                "COGS column is per-unit cost (multiply by Quantity)",
                value=bool(st.session_state["fin_options"]["cogs_is_unit_cost"]),
            )
            rev_net_disc = ac2.checkbox(
                "Revenue is already net of Discount",
                value=bool(st.session_state["fin_options"]["revenue_net_of_discount"]),
            )
            rev_net_ret = ac3.checkbox(
                "Revenue is already net of Returns",
                value=bool(st.session_state["fin_options"]["revenue_net_of_returns"]),
            )
            ac4, ac5 = st.columns(2)
            rev_inc_tax = ac4.checkbox(
                "Revenue includes Tax",
                value=bool(st.session_state["fin_options"]["revenue_includes_tax"]),
            )
            sub_tax = ac5.checkbox(
                "Deduct Tax from Revenue for net reporting",
                value=bool(st.session_state["fin_options"]["subtract_tax_for_net"]),
            )

            submitted = st.form_submit_button("✅ Confirm Mapping & Recalculate All Analytics", type="primary")
            if submitted:
                ok, errs, warns = validate_column_mapping(new_map, df.columns)
                if not ok:
                    for e in errs:
                        st.error(e)
                else:
                    st.session_state["mapping"] = new_map
                    st.session_state["mapping_confirmed"] = True
                    st.session_state["fin_options"] = {
                        "cogs_is_unit_cost": cogs_unit,
                        "revenue_net_of_discount": rev_net_disc,
                        "revenue_net_of_returns": rev_net_ret,
                        "revenue_includes_tax": rev_inc_tax,
                        "subtract_tax_for_net": sub_tax,
                    }
                    st.session_state["sales_fc"] = None
                    st.session_state["profit_fc"] = None
                    _run_core_analyses()
                    st.success("Column mappings confirmed and analytics refreshed!")
                    for w in warns:
                        st.warning(w)

        # Show what CANNOT be calculated honestly
        missing_caps = explain_missing_capabilities(st.session_state["mapping"])
        if missing_caps:
            st.divider()
            st.subheader("3. Analytics Capability Limitations (Current Mapping)")
            for note in missing_caps:
                st.info(f"ℹ️ {note}")

        # Optional separate operating expense sheet viewer
        if st.session_state["ext_expense_df"] is not None:
            st.divider()
            st.subheader("4. Linked Operating Expenses Sheet")
            st.caption(f"Mapping: `{st.session_state['ext_expense_mapping']}` (used exclusively for OpEx to prevent double-counting)")
            st.dataframe(st.session_state["ext_expense_df"].head(12), use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 4: DATA CLEANING
# ---------------------------------------------------------------------------

elif page == "Data Cleaning":
    st.title("🧹 Data Quality Audit & Cleaning")
    if _require_dataset():
        qr = st.session_state["quality_report"] or audit_data_quality(st.session_state["working_df"], st.session_state["mapping"])
        st.caption("Your **original uploaded dataset is always preserved** in memory. Inspect the quality report below before applying any cleaning operation.")

        c1, c2, c3, c4, c5 = st.columns(5)
        score = qr["quality_score"]
        c1.metric("Quality Score", f"{score}/100")
        c2.metric("Duplicates", f"{qr['duplicate_count']:,}")
        c3.metric("Invalid Dates", f"{qr['invalid_dates']:,}")
        c4.metric("Negative Qty", f"{qr['negative_quantities']:,}")
        c5.metric("Negative Rev", f"{qr['negative_revenues']:,}")

        st.subheader("Pre-Cleaning Data Quality Issues")
        if qr["issues"]:
            st.dataframe(pd.DataFrame(qr["issues"]), use_container_width=True, hide_index=True)
        else:
            st.success("No major data quality issues detected!")

        if not qr["missing_table"].empty:
            with st.expander("View Missing Values Breakdown", expanded=True):
                st.dataframe(qr["missing_table"], use_container_width=True, hide_index=True)

        if not qr["numeric_checks"].empty:
            with st.expander("View Numeric & Currency Format Checks"):
                st.dataframe(qr["numeric_checks"], use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("User-Approved Cleaning Operations")
        with st.form("cleaning_form"):
            cl1, cl2 = st.columns(2)
            opt_num = cl1.checkbox("Convert formatted currency/text columns to numbers", value=True)
            opt_date = cl1.checkbox("Parse mapped Date column", value=True)
            opt_trim = cl1.checkbox("Trim extra whitespace in text labels", value=True)
            opt_dup = cl1.checkbox("Remove exact duplicate rows (destructive)", value=False)
            opt_bad_dt = cl2.checkbox("Remove rows with invalid/missing dates (destructive)", value=False)
            opt_neg_q = cl2.checkbox("Exclude negative quantity rows (may remove returns!)", value=False)
            opt_neg_r = cl2.checkbox("Exclude negative revenue rows (may remove refunds!)", value=False)
            cat_strat = cl2.selectbox("Missing categorical labels", ["keep", "fill_unknown"], format_func=lambda x: "Keep as blank" if x == "keep" else "Fill with 'Unknown'")
            num_strat = cl2.selectbox("Missing numeric values", ["keep", "fill_zero", "fill_median"], format_func=lambda x: {"keep": "Keep as blank (safest)", "fill_zero": "Fill with 0", "fill_median": "Fill with median"}[x])

            apply_btn = st.form_submit_button("Apply Selected Cleaning Operations", type="primary")
            if apply_btn:
                cleaned_df, log = clean_dataset(
                    st.session_state["raw_df"],
                    st.session_state["mapping"],
                    options={
                        "convert_numeric": opt_num,
                        "parse_dates": opt_date,
                        "trim_text": opt_trim,
                        "drop_duplicates": opt_dup,
                        "drop_invalid_dates": opt_bad_dt,
                        "exclude_negative_qty": opt_neg_q,
                        "exclude_negative_rev": opt_neg_r,
                        "missing_categorical_strategy": cat_strat,
                        "missing_numeric_strategy": num_strat,
                    },
                )
                st.session_state["working_df"] = cleaned_df
                st.session_state["cleaning_log"] = log
                st.session_state["sales_fc"] = None
                st.session_state["profit_fc"] = None
                _run_core_analyses()
                st.success("Cleaning applied to working copy! Original uploaded dataset remains untouched.")
                st.rerun()

        if st.button("↩️ Restore Original Uploaded Dataset"):
            st.session_state["working_df"] = st.session_state["raw_df"].copy()
            st.session_state["cleaning_log"] = ["Restored exact original uploaded dataset."]
            st.session_state["sales_fc"] = None
            st.session_state["profit_fc"] = None
            _run_core_analyses()
            st.rerun()

        if st.session_state["cleaning_log"]:
            st.subheader("Cleaning Audit Log")
            for entry in st.session_state["cleaning_log"]:
                st.markdown(f"- {entry}")

# ---------------------------------------------------------------------------
# PAGE 5: FINANCIAL ANALYSIS
# ---------------------------------------------------------------------------

elif page == "Financial Analysis":
    st.title("💰 Financial Analysis Engine")
    if _require_dataset():
        fin = st.session_state["fin_result"]
        m = fin["metrics"]

        for w in fin.get("warnings", []):
            st.warning(f"⚠️ {w}")

        r1 = st.columns(4)
        with r1[0]:
            _render_kpi("Total Revenue", format_currency(m["total_revenue"]["value"], sym), m["total_revenue"]["status"], m["total_revenue"]["note"])
        with r1[1]:
            _render_kpi("Total COGS", format_currency(m["total_cogs"]["value"], sym), m["total_cogs"]["status"], m["total_cogs"]["note"])
        with r1[2]:
            gp = m["gross_profit"]["value"]
            _render_kpi("Gross Profit", format_currency(gp, sym), m["gross_profit"]["status"], m["gross_profit"]["note"], "profit" if (gp is not None and gp >= 0) else ("loss" if gp is not None else "muted"))
        with r1[3]:
            _render_kpi("Operating Expenses", format_currency(m["operating_expenses"]["value"], sym), m["operating_expenses"]["status"], m["operating_expenses"]["note"])

        r2 = st.columns(4)
        with r2[0]:
            op = m["operating_profit"]["value"]
            _render_kpi("Operating Profit", format_currency(op, sym), m["operating_profit"]["status"], m["operating_profit"]["note"], "profit" if (op is not None and op >= 0) else ("loss" if op is not None else "muted"))
        with r2[1]:
            _render_kpi("Profit Margin", format_percent(m["profit_margin_pct"]["value"]), m["profit_margin_pct"]["status"], m["profit_margin_pct"].get("basis", ""))
        with r2[2]:
            _render_kpi("Average Order Value", format_currency(m["average_order_value"]["value"], sym), m["average_order_value"]["status"], m["average_order_value"]["note"])
        with r2[3]:
            _render_kpi("Total Quantity Sold", format_number(m["total_quantity"]["value"]), m["total_quantity"]["status"], m["total_quantity"]["note"])

        # Product superlatives
        st.subheader("Key Product Benchmarks")
        p1, p2, p3, p4 = st.columns(4)
        hr = m["highest_revenue_product"]
        bs = m["best_selling_product"]
        ls = m["lowest_selling_product"]
        lmc = m["loss_making_products_count"]
        p1.metric("Highest-Revenue Product", hr.get("name", "N/A"), format_currency(hr.get("value"), sym) if hr.get("value") is not None else "Unavailable")
        p2.metric("Best-Selling Product", bs.get("name", "N/A"), f"{bs['value']:,.0f} units" if (bs.get("value") is not None and bs.get("metric_type") == "units") else ("N/A" if bs.get("value") is None else format_currency(bs["value"], sym)))
        p3.metric("Lowest-Selling Product", ls.get("name", "N/A"), f"{ls['value']:,.0f} units" if (ls.get("value") is not None and ls.get("metric_type") == "units") else ("N/A" if ls.get("value") is None else format_currency(ls["value"], sym)))
        p4.metric("Loss-Making Products", f"{int(lmc['value'])}" if lmc.get("value") is not None else "N/A", "Revenue < COGS" if lmc.get("value") is not None else "COGS missing")

        # Optional adjustments summary
        if any(m[k]["value"] is not None for k in ("total_discount", "total_tax", "total_returns")):
            d1, d2, d3 = st.columns(3)
            d1.metric("Total Discounts", format_currency(m["total_discount"]["value"], sym))
            d2.metric("Total Tax", format_currency(m["total_tax"]["value"], sym))
            d3.metric("Total Returns / Refunds", format_currency(m["total_returns"]["value"], sym))

        c_a, c_b = st.columns(2)
        with c_a:
            fig, rsn = chart_revenue_vs_expenses_profit(fin, sym)
            _render_chart_or_reason(fig, rsn)
        with c_b:
            fig, rsn = chart_profit_and_loss(fin, sym)
            _render_chart_or_reason(fig, rsn)

        c_c, c_d = st.columns(2)
        with c_c:
            fig, rsn = chart_product_revenue_pie(fin, sym)
            _render_chart_or_reason(fig, rsn)
        with c_d:
            fig, rsn = chart_expense_category_pie(fin, sym)
            _render_chart_or_reason(fig, rsn)

        if not fin["loss_making_products"].empty:
            st.subheader("⚠️ Loss-Making Products (Revenue < Direct COGS)")
            st.dataframe(fin["loss_making_products"], use_container_width=True, hide_index=True)

        with st.expander("Full Financial Metrics Summary & Methodology Notes"):
            st.dataframe(fin["summary_df"], use_container_width=True, hide_index=True)
            st.caption(fin["net_profit_note"])

        if not fin["product_pnl"].empty:
            with st.expander("Product-Level P&L Table"):
                st.dataframe(fin["product_pnl"], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 6: SALES ANALYSIS
# ---------------------------------------------------------------------------

elif page == "Sales Analysis":
    st.title("📈 Sales Analysis Engine")
    if _require_dataset():
        sales = st.session_state["sales_result"]
        if not sales or not sales.get("available"):
            st.warning(sales.get("reason", "Sales analysis unavailable.") if sales else "Sales analysis unavailable.")
        else:
            pi = sales.get("period_insights", {})
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Date Span", f"{sales['date_span_days']:,} days" if sales["date_span_days"] else "No dates")
            s2.metric("Overall Trend", sales["trend_direction"].replace("_", " ").title(), f"{sales['trend_slope_pct_per_period']:+.1f}%/period" if sales.get("trend_slope_pct_per_period") is not None else "")
            s3.metric("Best Month", pi["best_month"]["period"] if pi.get("best_month") else "N/A", format_currency(pi["best_month"]["revenue"], sym) if pi.get("best_month") else "")
            s4.metric("Lowest Month", pi["worst_month"]["period"] if pi.get("worst_month") else "N/A", format_currency(pi["worst_month"]["revenue"], sym) if pi.get("worst_month") else "")

            # Time granularity tabs
            tabs_lbl = ["Monthly", "Weekly", "Daily", "Yearly"]
            t_m, t_w, t_d, t_y = st.tabs(tabs_lbl)
            with t_m:
                fig, rsn = chart_monthly_sales_trend(sales, sym)
                _render_chart_or_reason(fig, rsn)
                if not sales["monthly_sales"].empty:
                    st.dataframe(sales["monthly_sales"], use_container_width=True, hide_index=True)
            with t_w:
                if not sales["weekly_sales"].empty:
                    st.line_chart(sales["weekly_sales"].set_index("Period")["Revenue"])
                    st.dataframe(sales["weekly_sales"], use_container_width=True, hide_index=True)
                else:
                    st.info("Insufficient date span for weekly aggregation (requires >= 14 days).")
            with t_d:
                fig, rsn = chart_daily_sales_trend(sales, sym)
                _render_chart_or_reason(fig, rsn)
                if not sales["daily_sales"].empty:
                    st.dataframe(sales["daily_sales"].tail(60), use_container_width=True, hide_index=True)
            with t_y:
                if not sales["yearly_sales"].empty:
                    st.bar_chart(sales["yearly_sales"].set_index("Period")["Revenue"])
                    st.dataframe(sales["yearly_sales"], use_container_width=True, hide_index=True)
                else:
                    st.info("No yearly data available.")

            st.divider()
            g1, g2 = st.columns(2)
            with g1:
                fig, rsn = chart_sales_growth(sales)
                _render_chart_or_reason(fig, rsn)
            with g2:
                fig, rsn = chart_category_performance(sales, sym)
                _render_chart_or_reason(fig, rsn)

            g3, g4 = st.columns(2)
            with g3:
                fig, rsn = chart_regional_sales(sales, sym)
                _render_chart_or_reason(fig, rsn)
            with g4:
                fig, rsn = chart_branch_performance(sales, sym)
                _render_chart_or_reason(fig, rsn)

            if not sales["weekday_seasonality"].empty:
                st.subheader("Seasonality Patterns")
                sc1, sc2 = st.columns(2)
                with sc1:
                    st.markdown(f"**Average Daily Sales by Weekday** (Peak: **{sales['peak_weekday']}**)")
                    st.bar_chart(sales["weekday_seasonality"].set_index("Weekday")["Avg_Daily_Revenue"])
                with sc2:
                    if not sales["month_seasonality"].empty:
                        st.markdown(f"**Average Monthly Sales by Calendar Month** (Peak: **{sales['peak_month']}**)")
                        st.bar_chart(sales["month_seasonality"].set_index("Month")["Avg_Monthly_Revenue"])

            if not sales["customer_sales"].empty:
                with st.expander("Top Customers by Revenue"):
                    st.dataframe(sales["customer_sales"].head(20), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 7: SALES PREDICTION (ML)
# ---------------------------------------------------------------------------

elif page == "Sales Prediction":
    st.title("🤖 Machine Learning Sales Prediction")
    st.caption("Uses strictly **chronological validation** (never random splitting), leak-free lag/rolling features, baseline comparison, and Joblib model persistence.")

    if _require_dataset():
        with st.expander("⚙️ Forecasting Settings", expanded=True):
            fc1, fc2, fc3, fc4 = st.columns(4)
            freq_choice = fc1.selectbox(
                "Time Granularity",
                ["Auto", "Daily (D)", "Weekly (W)", "Monthly (MS)"],
            )
            freq_map = {"Auto": None, "Daily (D)": "D", "Weekly (W)": "W-MON", "Monthly (MS)": "MS"}
            missing_policy = fc2.selectbox(
                "Missing Date Policy",
                ["leave_gaps", "fill_zero", "forward_fill", "interpolate"],
                format_func=lambda x: {
                    "leave_gaps": "Leave gaps (do NOT assume 0)",
                    "fill_zero": "Treat missing dates as 0 sales",
                    "forward_fill": "Forward-fill previous value",
                    "interpolate": "Linear interpolation",
                }[x],
            )
            horizon_days = fc3.slider("Forecast Horizon (Days)", min_value=7, max_value=90, value=30, step=1)
            run_prod_fc = fc4.checkbox("Also forecast top products", value=True)

            allow_neg = st.checkbox("Allow negative sales predictions (e.g., if modeling net returns)", value=False)
            train_clicked = st.button("🚀 Train Models & Generate Sales Forecast", type="primary")

        if train_clicked:
            with st.spinner("Training Baseline, Linear Regression, Random Forest, Gradient Boosting & ETS chronologically..."):
                res = train_and_forecast_sales(
                    st.session_state["working_df"],
                    st.session_state["mapping"],
                    missing_date_policy=missing_policy,
                    freq=freq_map[freq_choice],
                    horizon_days=horizon_days,
                    allow_negative=allow_neg,
                    save_model=True,
                    dataset_label=st.session_state["company_name"],
                    target_col="revenue",
                )
                st.session_state["sales_fc"] = res

                if run_prod_fc and res.get("available"):
                    st.session_state["product_fc"] = forecast_top_products(
                        st.session_state["working_df"],
                        st.session_state["mapping"],
                        top_n=5,
                        missing_date_policy=missing_policy,
                        horizon_days=30,
                    )

                # Save metrics & prediction to SQLite
                if res.get("available") and st.session_state.get("db_enabled") and st.session_state.get("db_dataset_id"):
                    db = _get_db()
                    db.save_model_performance(
                        st.session_state["db_dataset_id"],
                        "sales_revenue",
                        res["comparison_records"],
                        model_path=res.get("saved_model_path"),
                    )
                    db.save_prediction(
                        st.session_state["db_dataset_id"],
                        "sales_revenue",
                        horizon_days,
                        res["best_model_name"],
                        res["horizons"]["next_30_days"],
                        res["forecast_df"].to_dict(orient="records"),
                    )
                _run_core_analyses()

        res = st.session_state["sales_fc"]
        if res is None:
            st.info("Configure your missing-date policy and click **Train Models & Generate Sales Forecast** to run chronological model comparison.")
        elif not res.get("available"):
            st.error(f"Cannot generate sales forecast: {res.get('reason')}")
        else:
            for w in res.get("warnings", []):
                st.warning(f"⚠️ {w}")

            hz = res["horizons"]
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                _render_kpi("Next Day Sales", format_currency(hz["next_day"], sym), "predicted", "Statistical estimate", "estimate")
            with h2:
                _render_kpi("Next 7 Days Sales", format_currency(hz["next_7_days"], sym), "predicted", "Sum of 7-day forecast", "estimate")
            with h3:
                _render_kpi("Next 30 Days Sales", format_currency(hz["next_30_days"], sym), "predicted", "Sum of 30-day forecast", "estimate")
            with h4:
                _render_kpi("Next Month Sales", format_currency(hz["next_month"], sym), "predicted", hz["next_month_basis"], "estimate")

            st.success(
                f"🏆 **Selected Best Model:** `{res['best_model_name']}`  |  "
                f"**Holdout WAPE:** `{format_percent(res['best_metrics']['wape'])}`  |  "
                f"**MAE:** `{format_currency(res['best_metrics']['mae'], sym)}`  |  "
                f"**RMSE:** `{format_currency(res['best_metrics']['rmse'], sym)}`  |  "
                f"**Reliability:** `{res['reliability']}`"
            )
            if res.get("saved_model_path"):
                st.caption(f"💾 Trained model saved via Joblib: `{res['saved_model_path']}`")

            fig, rsn = chart_actual_vs_predicted_sales(res, sym)
            _render_chart_or_reason(fig, rsn)

            mc1, mc2 = st.columns([1.2, 1])
            with mc1:
                st.subheader("Chronological Holdout Model Comparison")
                st.dataframe(res["model_comparison"], use_container_width=True, hide_index=True)
            with mc2:
                fig_m, rsn_m = chart_model_comparison(res)
                _render_chart_or_reason(fig_m, rsn_m)

            with st.expander("View Full Forecast Schedule & Confidence Intervals"):
                st.dataframe(res["forecast_df"], use_container_width=True, hide_index=True)

            if st.session_state["product_fc"]:
                pfc = st.session_state["product_fc"]
                st.subheader("Product-Wise 30-Day Sales Forecasts (Top Products)")
                if pfc.get("available"):
                    st.dataframe(pfc["results"], use_container_width=True, hide_index=True)
                    if pfc.get("skipped"):
                        st.caption("Skipped due to insufficient history: " + ", ".join(pfc["skipped"]))
                else:
                    st.info(pfc.get("reason", "Product-wise forecasts unavailable."))

            with st.expander("Accuracy, Gaps & Forecast Limitations"):
                st.json(res["gap_report"])
                for lim in res.get("limitations", []):
                    st.markdown(f"- {lim}")

# ---------------------------------------------------------------------------
# PAGE 8: PROFIT AND LOSS PREDICTION
# ---------------------------------------------------------------------------

elif page == "Profit and Loss Prediction":
    st.title("📉 Profit & Loss Prediction")
    st.caption("Predicts future Revenue, COGS, Operating Expenses, and Operating Profit ONLY when historical cost information exists.")

    if _require_dataset():
        horizon_p = st.slider("Projection Horizon (Days)", min_value=14, max_value=90, value=30, step=1)
        if st.button("🔮 Generate Profit & Loss Projection", type="primary"):
            with st.spinner("Forecasting revenue, direct costs, operating expenses & risk indicators..."):
                p_res = predict_profit_and_loss(
                    st.session_state["working_df"],
                    st.session_state["mapping"],
                    cogs_is_unit_cost=bool(st.session_state["fin_options"].get("cogs_is_unit_cost", False)),
                    horizon_days=horizon_p,
                    external_expenses_df=st.session_state["ext_expense_df"],
                    external_expense_mapping=st.session_state["ext_expense_mapping"],
                    sales_forecast_result=st.session_state["sales_fc"] if horizon_p == 30 else None,
                )
                st.session_state["profit_fc"] = p_res
                _run_core_analyses()

        pfc = st.session_state["profit_fc"]
        if pfc is None:
            if not st.session_state["fin_result"]["has_cost_data"]:
                st.warning(
                    "⚠️ Cost of Goods Sold (COGS) is NOT mapped in this dataset. "
                    "Profit & Loss prediction cannot be performed without cost data. Please use **Sales Prediction** for revenue forecasting only."
                )
            else:
                st.info("Click **Generate Profit & Loss Projection** to forecast expected future profit, loss, margin, and risk indicators.")
        elif not pfc.get("available"):
            st.error(pfc.get("reason", "Profit prediction unavailable."))
        else:
            for w in pfc.get("warnings", []):
                st.warning(f"⚠️ {w}")

            st.subheader(f"Estimated Future Results — Next {pfc['horizon_days']} Days (PREDICTED / NOT ACTUAL)")
            pc1, pc2, pc3, pc4 = st.columns(4)
            with pc1:
                _render_kpi("Expected Revenue", format_currency(pfc["expected_revenue"], sym), "predicted", f"Model: {pfc['revenue_model_name']}", "estimate")
            with pc2:
                _render_kpi("Expected COGS", format_currency(pfc["expected_cogs"], sym), "predicted", pfc["cogs_method"], "estimate")
            with pc3:
                _render_kpi("Expected OpEx", format_currency(pfc["expected_operating_expenses"], sym) if pfc["expected_operating_expenses"] is not None else "N/A", "predicted" if pfc["expected_operating_expenses"] is not None else "unavailable", pfc["opex_method"])
            with pc4:
                bottom = pfc["expected_operating_profit"] if pfc["expected_operating_profit"] is not None else pfc["expected_gross_profit"]
                lbl = "Expected Operating Profit" if pfc["opex_included"] else "Expected Gross Profit"
                _render_kpi(
                    lbl,
                    format_currency(bottom, sym),
                    "predicted",
                    f"{pfc['expected_status']} | Margin: {format_percent(pfc['estimated_profit_margin_pct'])}",
                    "profit" if bottom >= 0 else "loss",
                )

            st.markdown(f"**Overall Financial Risk Indicator:** `{pfc['overall_risk']}`")
            for ind in pfc.get("risk_indicators", []):
                st.markdown(f"- **[{ind['level']}] {ind['indicator']}:** {ind['detail']}")

            fig_wf, rsn_wf = chart_profit_forecast_waterfall(pfc, sym)
            _render_chart_or_reason(fig_wf, rsn_wf)

            col_h, col_f = st.columns(2)
            with col_h:
                st.subheader("Actual Historical Benchmark (Monthly)")
                st.dataframe(pfc["historical_monthly_df"].tail(6), use_container_width=True, hide_index=True)
            with col_f:
                st.subheader("Estimated Future Schedule")
                st.dataframe(pfc["projection_df"], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 9: AI BUSINESS INSIGHTS
# ---------------------------------------------------------------------------

elif page == "AI Business Insights":
    st.title("💡 AI Business Insights & Recommendations")
    if _require_dataset():
        ins_res = st.session_state["insights_result"]
        if not ins_res:
            _run_core_analyses()
            ins_res = st.session_state["insights_result"]

        st.caption(f"Engine Mode: **{ins_res['mode']}** — All numerical figures are strictly computed by Python; zero hallucinated numbers.")

        if ins_res.get("llm_narrative"):
            st.info(f"**Executive AI Narrative (Verified Facts Only):**\n\n{ins_res['llm_narrative']}")

        for ins in ins_res.get("insights", []):
            pr = ins.get("priority", "Opportunity")
            st.markdown(
                f"""
                <div class="insight-card {pr}">
                    <strong>[{pr.upper()}] {ins['category']} — {ins['title']}</strong><br/>
                    <span><b>Finding:</b> {ins['finding']}</span><br/>
                    <span><b>Recommended Action:</b> {ins['recommendation']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# PAGE 10: AI BUSINESS CHATBOT
# ---------------------------------------------------------------------------

elif page == "AI Business Chatbot":
    st.title("💬 AI Business Chatbot")
    st.caption("Ask questions about your **currently uploaded dataset**. Answers distinguish **Actual**, **Estimated**, and **Predicted** figures.")

    if _require_dataset():
        # Quick prompt buttons
        st.markdown("**Quick Questions:**")
        q_cols = st.columns(4)
        sample_qs = [
            "What is my total revenue?",
            "Am I making a profit or loss?",
            "Which product has the highest sales?",
            "Predict my sales for the next 30 days.",
        ]
        queued_q = None
        for idx, sq in enumerate(sample_qs):
            if q_cols[idx].button(sq, use_container_width=True):
                queued_q = sq

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_input = st.chat_input("Ask about revenue, profit, loss-making products, expenses, best month, or forecasts...")
        prompt = queued_q or user_input
        if prompt:
            st.session_state["chat_history"].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            reply = answer_business_question(
                prompt,
                st.session_state["fin_result"],
                st.session_state["sales_result"],
                st.session_state["sales_fc"],
                st.session_state["profit_fc"],
                st.session_state["quality_report"],
                sym,
            )
            st.session_state["chat_history"].append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)

# ---------------------------------------------------------------------------
# PAGE 11: DOWNLOAD REPORTS
# ---------------------------------------------------------------------------

elif page == "Download Reports":
    st.title("📥 Download Executive Reports")
    st.write("Export formatted **PDF** and **Excel (.xlsx)** reports containing verified actuals, charts/tables, ML forecasts, insights, and limitations.")

    if _require_dataset():
        company_export = st.text_input("Report Title / Company Name", value=st.session_state["company_name"])
        save_copy = st.checkbox("Also save a copy inside the project `output/` folder", value=True)
        date_range = st.session_state["sales_result"].get("date_range") if st.session_state["sales_result"] else None

        report_types = [
            "Complete Executive Analytics Report",
            "Financial Analysis Report",
            "Sales Analysis Report",
            "Sales Prediction Report",
            "Profit and Loss Report",
            "Data Quality Report",
        ]

        for rtype in report_types:
            c1, c2, c3 = st.columns([2.6, 1, 1])
            c1.markdown(f"**{rtype}**")
            if c2.button("Generate PDF", key=f"pdf_{rtype}", use_container_width=True):
                pdf_bytes, pdf_name = generate_pdf_report(
                    rtype,
                    company_export,
                    currency_symbol=sym,
                    date_range=date_range,
                    fin=st.session_state["fin_result"],
                    sales=st.session_state["sales_result"],
                    sales_fc=st.session_state["sales_fc"],
                    profit_fc=st.session_state["profit_fc"],
                    quality_report=st.session_state["quality_report"],
                    insights_result=st.session_state["insights_result"],
                    save_to_output=save_copy,
                )
                st.session_state[f"dl_pdf_{rtype}"] = (pdf_bytes, pdf_name)
            if f"dl_pdf_{rtype}" in st.session_state:
                pb, pn = st.session_state[f"dl_pdf_{rtype}"]
                c2.download_button("⬇ Download PDF", data=pb, file_name=pn, mime="application/pdf", key=f"save_pdf_{rtype}", use_container_width=True)

            if c3.button("Generate Excel", key=f"xlsx_{rtype}", use_container_width=True):
                xlsx_bytes, xlsx_name = generate_excel_report(
                    rtype,
                    company_export,
                    currency_symbol=sym,
                    date_range=date_range,
                    fin=st.session_state["fin_result"],
                    sales=st.session_state["sales_result"],
                    sales_fc=st.session_state["sales_fc"],
                    profit_fc=st.session_state["profit_fc"],
                    quality_report=st.session_state["quality_report"],
                    insights_result=st.session_state["insights_result"],
                    save_to_output=save_copy,
                )
                st.session_state[f"dl_xlsx_{rtype}"] = (xlsx_bytes, xlsx_name)
            if f"dl_xlsx_{rtype}" in st.session_state:
                xb, xn = st.session_state[f"dl_xlsx_{rtype}"]
                c3.download_button(
                    "⬇ Download XLSX",
                    data=xb,
                    file_name=xn,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"save_xlsx_{rtype}",
                    use_container_width=True,
                )
            st.divider()

st.markdown("---")
st.caption("Universal AI Business Analytics & Sales Prediction System | Actual financial figures and ML forecast estimates are strictly separated.")
