
# ============================================================
# CARE TRANSITION EFFICIENCY & PLACEMENT OUTCOME ANALYTICS
# UAC PROGRAM — OPERATIONAL ANALYTICS
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from metrics import clean_and_engineer

import re


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="UAC Program Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main {
    background-color: #F7F9FC;
}
h1, h2, h3 {
    color: #17365D;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 14px;
    border-radius: 9px;
    border: 1px solid #E2E8F0;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. DATA LOADING AND VALIDATION
# ============================================================

REQUIRED_COLUMNS = [
    "Date",
    "CBP_Intake",
    "CBP_Transfers",
    "CBP_Custody",
    "HHS_Care",
    "HHS_Discharges"
]


def normalize_source_columns(data):
    """Standardise common HHS CSV header variations."""
    aliases = {
        "date": "Date", "reportingdate": "Date",
        "cbpintake": "CBP_Intake", "cbpdailyintake": "CBP_Intake",
        "cbptransfers": "CBP_Transfers", "cbpdailytransfers": "CBP_Transfers",
        "cbpcustody": "CBP_Custody", "cbpincustody": "CBP_Custody",
        "hhscare": "HHS_Care", "hhsdailycare": "HHS_Care",
        "hhsdischarges": "HHS_Discharges", "hhsdailydischarges": "HHS_Discharges"
    }
    rename_map = {}
    for column in data.columns:
        key = re.sub(r"[^a-z0-9]", "", str(column).lower())
        if key in aliases:
            rename_map[column] = aliases[key]
    return data.rename(columns=rename_map)


def ensure_dashboard_features(data):
    """Add compatibility fields required by the existing dashboard."""
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    numeric_columns = ["CBP_Intake", "CBP_Transfers", "CBP_Custody", "HHS_Care", "HHS_Discharges"]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if "Total_Active_Backlog" not in data.columns:
        data["Total_Active_Backlog"] = data["CBP_Custody"] + data["HHS_Care"]
    if "Reporting_Gap_Days" not in data.columns:
        data["Reporting_Gap_Days"] = data["Date"].diff().dt.days
    if "Transfer_Efficiency" not in data.columns:
        data["Transfer_Efficiency"] = np.where(data["CBP_Custody"] > 0, data["CBP_Transfers"] / data["CBP_Custody"] * 100, np.nan)
    if "Discharge_Effectiveness" not in data.columns:
        data["Discharge_Effectiveness"] = np.where(data["HHS_Care"] > 0, data["HHS_Discharges"] / data["HHS_Care"] * 100, np.nan)
    if "Backlog_Change" not in data.columns:
        data["Backlog_Change"] = data["Total_Active_Backlog"].diff()
    if "Backlog_Change_Pct" not in data.columns:
        data["Backlog_Change_Pct"] = data["Total_Active_Backlog"].pct_change(fill_method=None) * 100
    if "Backlog_Accumulation_Rate" not in data.columns:
        data["Backlog_Accumulation_Rate"] = data["Backlog_Change"] / data["Reporting_Gap_Days"].replace(0, np.nan)
    if "Net_Pipeline_Flow" not in data.columns:
        data["Net_Pipeline_Flow"] = data["CBP_Intake"] - data["HHS_Discharges"]
    if "Month" not in data.columns:
        data["Month"] = data["Date"].dt.to_period("M")
    if "Weekday" not in data.columns:
        data["Weekday"] = data["Date"].dt.day_name()
    if "Day_Type" not in data.columns:
        data["Day_Type"] = np.where(data["Date"].dt.dayofweek >= 5, "Weekend", "Weekday")
    if "Backlog_Status" not in data.columns:
        data["Backlog_Status"] = np.select(
            [data["Backlog_Change_Pct"] > 1, data["Backlog_Change_Pct"] < -1],
            ["Accumulating", "Declining"], default="Relatively Stable"
        )

    # The metrics module has used both rolling-average column names.
    if "Total_Active_Backlog_Rolling_Avg" not in data.columns:
        if "Backlog_Rolling_Avg" in data.columns:
            data["Total_Active_Backlog_Rolling_Avg"] = data["Backlog_Rolling_Avg"]
        else:
            data["Total_Active_Backlog_Rolling_Avg"] = data["Total_Active_Backlog"].rolling(7, min_periods=7).mean()

    if "CBP_Stock_Change" not in data.columns:
        data["CBP_Stock_Change"] = data["CBP_Custody"].diff()
    if "Expected_CBP_Change" not in data.columns:
        data["Expected_CBP_Change"] = data["CBP_Intake"] - data["CBP_Transfers"]
    if "CBP_Reconciliation_Difference" not in data.columns:
        data["CBP_Reconciliation_Difference"] = data["CBP_Stock_Change"] - data["Expected_CBP_Change"]
    if "HHS_Stock_Change" not in data.columns:
        data["HHS_Stock_Change"] = data["HHS_Care"].diff()
    if "Expected_HHS_Change" not in data.columns:
        data["Expected_HHS_Change"] = data["CBP_Transfers"] - data["HHS_Discharges"]
    if "HHS_Reconciliation_Difference" not in data.columns:
        data["HHS_Reconciliation_Difference"] = data["HHS_Stock_Change"] - data["Expected_HHS_Change"]
    return data


@st.cache_data
def load_data():
    project_folder = Path(__file__).resolve().parent
    csv_files = list(project_folder.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("No CSV files found in the project folder.")

    # Prefer the original source file; avoid accidentally loading an export.
    source_name = "hhs_unaccompanied_alien_children_program.csv"
    csv_files.sort(key=lambda file: (
        0 if file.name.lower() == source_name else 1,
        1 if any(word in file.name.lower() for word in ["cleaned", "filtered", "monthly", "export"]) else 0,
        file.name.lower()
    ))

    selected_file = None
    raw_data = None
    for file in csv_files:
        try:
            candidate = normalize_source_columns(pd.read_csv(file, nrows=5))
            if all(column in candidate.columns for column in REQUIRED_COLUMNS):
                raw_data = normalize_source_columns(pd.read_csv(file))
                selected_file = file
                break
        except Exception:
            continue

    if raw_data is None:
        raise ValueError(
            "Could not identify the original HHS daily dataset. Keep "
            "HHS_Unaccompanied_Alien_Children_Program.csv in the project "
            "folder and check its six operational columns."
        )

    # Measure source-data quality before feature engineering.
    source_missing_values = int(raw_data.isna().sum().sum())
    source_duplicates = int(raw_data.duplicated().sum())
    source_invalid_dates = int(pd.to_datetime(raw_data["Date"], errors="coerce").isna().sum())
    source_record_count = len(raw_data)

    # metrics.py performs the main cleaning and feature engineering.
    data, quality = clean_and_engineer(raw_data)
    if data.empty:
        raise ValueError("No valid records remain after data cleaning.")
    data = ensure_dashboard_features(data)

    return (
        data,
        quality,
        source_missing_values,
        source_duplicates,
        source_invalid_dates,
        source_record_count,
        selected_file,
    )


(
    data,
    quality,
    source_missing_values,
    source_duplicates,
    source_invalid_dates,
    source_record_count,
    selected_file,
) = load_data()

st.title("UAC Care Transition Analytics")
st.caption(f"Source: {selected_file.name}")

min_date = data["Date"].min().date()
max_date = data["Date"].max().date()
start_date, end_date = st.sidebar.date_input(
    "Reporting date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(start_date, tuple):
    start_date, end_date = start_date

filtered_df = data[
    (data["Date"].dt.date >= start_date)
    & (data["Date"].dt.date <= end_date)
].copy()

df = filtered_df

if df.empty:
    st.warning("No records are available for the selected date range.")
    st.stop()

monthly_data = (
    df.set_index("Date")
    .resample("ME")
    .agg({
        "CBP_Intake": "sum",
        "CBP_Transfers": "sum",
        "CBP_Custody": "mean",
        "HHS_Care": "mean",
        "HHS_Discharges": "sum",
        "Total_Active_Backlog": "mean",
    })
    .reset_index()
)

backlog = df["Total_Active_Backlog"]
stability_analysis = pd.DataFrame({
    "Metric": ["Mean Backlog", "Backlog Standard Deviation", "Maximum Backlog", "Minimum Backlog"],
    "Value": [backlog.mean(), backlog.std(), backlog.max(), backlog.min()],
})

weekday_data = (
    df.groupby("Weekday", as_index=False)["Total_Active_Backlog"]
    .mean()
    .sort_values("Total_Active_Backlog", ascending=False)
)

reconciliation_data = df[[
    "Date",
    "CBP_Reconciliation_Difference",
    "HHS_Reconciliation_Difference",
]].copy()

sustained_patterns = df[
    df["Backlog_Status"].isin(["Accumulating", "Declining"])
][["Date", "Total_Active_Backlog", "Backlog_Status"]].copy()

operational_change_analysis = df[[
    "Date",
    "Backlog_Change",
    "Backlog_Change_Pct",
    "Backlog_Accumulation_Rate",
]].copy()

eda_summary = pd.DataFrame({
    "Metric": [
        "Mean CBP Custody",
        "Mean HHS Care",
        "Mean Combined Active Backlog",
        "Maximum Combined Active Backlog",
        "Minimum Combined Active Backlog",
        "Mean CBP Intake",
        "Mean HHS Discharges",
    ],
    "Value": [
        df["CBP_Custody"].mean(),
        df["HHS_Care"].mean(),
        df["Total_Active_Backlog"].mean(),
        df["Total_Active_Backlog"].max(),
        df["Total_Active_Backlog"].min(),
        df["CBP_Intake"].mean(),
        df["HHS_Discharges"].mean(),
    ],
})
eda_summary["Value"] = eda_summary["Value"].round(2)


# ============================================================
# DASHBOARD KPI CARDS AND VISUALIZATIONS
# ============================================================

st.divider()
st.header("UAC Operational Performance Overview")

# KPI CARDS
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total CBP Intake",
        f"{df['CBP_Intake'].sum():,.0f}"
    )

with col2:
    st.metric(
        "Total CBP Transfers",
        f"{df['CBP_Transfers'].sum():,.0f}"
    )

with col3:
    st.metric(
        "Total HHS Discharges",
        f"{df['HHS_Discharges'].sum():,.0f}"
    )

with col4:
    st.metric(
        "Average Active Backlog",
        f"{df['Total_Active_Backlog'].mean():,.0f}"
    )

# CHART 1: MONTHLY CBP AND HHS OPERATIONS
st.subheader("1. Monthly Operational Trends")

fig1 = px.line(
    monthly_data,
    x="Date",
    y=["CBP_Intake", "CBP_Transfers", "HHS_Discharges"],
    markers=True,
    title="Monthly Intake, Transfers and Discharges"
)

fig1.update_layout(
    xaxis_title="Month",
    yaxis_title="Number of Children",
    legend_title="Operational Metric",
    template="plotly_white"
)

st.plotly_chart(fig1, use_container_width=True)

# CHART 2: ACTIVE BACKLOG TREND
st.subheader("2. Combined Active Backlog Trend")

fig2 = px.line(
    monthly_data,
    x="Date",
    y="Total_Active_Backlog",
    markers=True,
    title="Monthly Average Combined Active Backlog"
)

fig2.update_layout(
    xaxis_title="Month",
    yaxis_title="Average Active Backlog",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

# CHART 3: CBP CUSTODY AND HHS CARE
st.subheader("3. CBP Custody vs HHS Care")

fig3 = px.line(
    monthly_data,
    x="Date",
    y=["CBP_Custody", "HHS_Care"],
    markers=True,
    title="Average Monthly CBP Custody and HHS Care"
)

fig3.update_layout(
    xaxis_title="Month",
    yaxis_title="Average Number of Children",
    template="plotly_white"
)

st.plotly_chart(fig3, use_container_width=True)

st.success("KPI cards and operational charts loaded successfully.")

st.caption(
    "Final historical EDA summary calculated using "
    "the complete dataset."
)

st.dataframe(
    eda_summary,
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# 32. DATA LIMITATIONS AND METHODOLOGY
# ============================================================

st.divider()

st.header("25. Data Limitations and Methodology")

st.markdown("""
1. The analysis uses aggregate operational records.

2. Reporting dates may not be consecutive.

3. Monthly flow totals should be interpreted alongside
   monthly reporting coverage.

4. Combined active backlog is calculated as CBP custody
   plus HHS care.

5. Discharges recorded in a period may relate to children
   who entered before that period.

6. Individual waiting times and reunification probabilities
   cannot be calculated without individual identifiers
   and timestamps.

7. Medical screening, sheltering and case-management
   indicators are not separately measured.

8. Statistical anomalies do not automatically indicate
   operational errors.

9. Observed relationships do not establish causation.

10. Operational ratios are descriptive and should not be
    interpreted as individual transition probabilities.

11. Stock reconciliation differences require further
    investigation and may reflect timing, reporting or
    other unmeasured operational factors.

12. Statistical alert thresholds are analytical indicators,
    not official government operational limits.
""")


# ============================================================
# 33. EXPORT ANALYTICAL DATA
# ============================================================

st.divider()

st.header("26. Export Analytical Data")

st.download_button(
    "Download Filtered Daily Dataset",

    data=filtered_df.to_csv(
        index=False
    ).encode("utf-8"),

    file_name="filtered_uac_data.csv",

    mime="text/csv"
)

st.download_button(
    "Download Monthly Analysis",

    data=monthly_data.to_csv(
        index=False
    ).encode("utf-8"),

    file_name="monthly_uac_analysis.csv",

    mime="text/csv"
)

st.download_button(
    "Download Operational Stability",

    data=stability_analysis.to_csv().encode("utf-8"),

    file_name="operational_stability.csv",

    mime="text/csv"
)

st.download_button(
    "Download Weekday Analysis",

    data=weekday_data.to_csv(
        index=False
    ).encode("utf-8"),

    file_name="weekday_analysis.csv",

    mime="text/csv"
)

st.download_button(
    "Download Stock Reconciliation",

    data=reconciliation_data.to_csv(
        index=False
    ).encode("utf-8"),

    file_name="stock_reconciliation.csv",

    mime="text/csv"
)

st.download_button(
    "Download Sustained Backlog Patterns",

    data=sustained_patterns.to_csv(
        index=False
    ).encode("utf-8"),

    file_name="sustained_backlog_patterns.csv",

    mime="text/csv"
)

st.download_button(
    "Download Operational Changes",

    data=operational_change_analysis.to_csv(
        index=False
    ).encode("utf-8"),

    file_name="operational_changes.csv",

    mime="text/csv"
)

st.download_button(
    "Download Final EDA Summary",

    data=eda_summary.to_csv(
        index=False
    ).encode("utf-8"),

    file_name="final_eda_summary.csv",

    mime="text/csv"
)


# ============================================================
# 34. FOOTER
# ============================================================

st.divider()

st.caption(
    "UAC Program Analytics | Data Science Internship Project"
)

st.caption(
    "Developed using Python, Pandas, NumPy, Plotly and Streamlit."
)
