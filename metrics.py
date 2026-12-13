
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "Date",
    "CBP_Intake",
    "CBP_Transfers",
    "CBP_Custody",
    "HHS_Care",
    "HHS_Discharges"
]


COLUMN_ALIASES = {
    "Date": ["Date", "date", "Reporting Date"],
    "CBP_Intake": [
        "CBP_Intake",
        "Children apprehended and placed in CBP custody"
    ],
    "CBP_Transfers": [
        "CBP_Transfers",
        "Children transferred out of CBP custody"
    ],
    "CBP_Custody": [
        "CBP_Custody",
        "Children in CBP custody"
    ],
    "HHS_Care": [
        "HHS_Care",
        "Children in HHS Care"
    ],
    "HHS_Discharges": [
        "HHS_Discharges",
        "Children discharged from HHS Care"
    ]
}


def clean_and_engineer(
    raw_data,
    rolling_window=7,
    stability_window=28,
    minimum_stability_observations=7
):

    if rolling_window < 1 or stability_window < 2:
        raise ValueError("Invalid rolling window.")

    data = raw_data.copy()
    original_count = len(data)

    # Standardize column names
    rename_map = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in data.columns:
                rename_map[alias] = canonical
                break

    data = data.rename(columns=rename_map)

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = data[REQUIRED_COLUMNS].copy()

    # Convert dates
    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    # Convert numeric columns
    for col in REQUIRED_COLUMNS[1:]:
        data[col] = pd.to_numeric(
            data[col]
            .astype("string")
            .str.replace(",", "", regex=False)
            .str.strip(),
            errors="coerce"
        )

    # Data quality checks
    invalid_dates = int(data["Date"].isna().sum())

    missing_values = int(
        data[REQUIRED_COLUMNS].isna().sum().sum()
    )

    duplicate_records = int(data.duplicated().sum())

    negative_counts = {}

    for col in REQUIRED_COLUMNS[1:]:
        negative_counts[col] = int(
            (data[col] < 0).sum()
        )

        data.loc[data[col] < 0, col] = np.nan

    # Remove invalid records
    data = data.drop_duplicates()

    data = data.dropna(
        subset=REQUIRED_COLUMNS
    ).copy()

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    if data.empty:
        raise ValueError(
            "No valid records remain after cleaning."
        )

    # Active backlog
    data["Total_Active_Backlog"] = (
        data["CBP_Custody"] + data["HHS_Care"]
    )

    # Transfer efficiency
    data["Transfer_Efficiency"] = np.where(
        data["CBP_Custody"] > 0,
        data["CBP_Transfers"]
        / data["CBP_Custody"] * 100,
        np.nan
    )

    # Discharge effectiveness
    data["Discharge_Effectiveness"] = np.where(
        data["HHS_Care"] > 0,
        data["HHS_Discharges"]
        / data["HHS_Care"] * 100,
        np.nan
    )

    # Net pipeline flow
    data["Net_Pipeline_Flow"] = (
        data["CBP_Intake"] - data["HHS_Discharges"]
    )

    # Backlog change
    data["Backlog_Change"] = (
        data["Total_Active_Backlog"].diff()
    )

    # Reporting gap
    data["Reporting_Gap_Days"] = (
        data["Date"].diff().dt.days
    )

    # Backlog accumulation rate
    data["Backlog_Accumulation_Rate"] = np.where(
        data["Reporting_Gap_Days"] > 0,
        data["Backlog_Change"]
        / data["Reporting_Gap_Days"],
        np.nan
    )

    # Backlog percentage change
    data["Backlog_Change_Pct"] = (
        data["Total_Active_Backlog"]
        .pct_change(fill_method=None) * 100
    )

    # FIXED: Backlog status classification
    accumulating = (
        data["Backlog_Change_Pct"]
        .gt(1)
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    declining = (
        data["Backlog_Change_Pct"]
        .lt(-1)
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    data["Backlog_Status"] = np.select(
        [accumulating, declining],
        ["Accumulating", "Declining"],
        default="Relatively Stable"
    )

    # Weekday and weekend classification
    data["Weekday"] = (
        data["Date"].dt.day_name()
    )

    data["Day_Type"] = np.where(
        data["Date"].dt.dayofweek >= 5,
        "Weekend",
        "Weekday"
    )

    # Rolling averages
    for col in [
        "CBP_Intake",
        "CBP_Transfers",
        "HHS_Discharges",
        "Total_Active_Backlog"
    ]:

        data[f"{col}_Rolling_Avg"] = (
            data[col].rolling(rolling_window).mean()
        )

    # Monthly information
    data["Month"] = (
        data["Date"].dt.to_period("M")
    )

    # CBP reconciliation
    data["CBP_Stock_Change"] = (
        data["CBP_Custody"].diff()
    )

    data["Expected_CBP_Change"] = (
        data["CBP_Intake"] - data["CBP_Transfers"]
    )

    data["CBP_Reconciliation_Difference"] = (
        data["CBP_Stock_Change"]
        - data["Expected_CBP_Change"]
    )

    # HHS reconciliation
    data["HHS_Stock_Change"] = (
        data["HHS_Care"].diff()
    )

    data["Expected_HHS_Change"] = (
        data["CBP_Transfers"] - data["HHS_Discharges"]
    )

    data["HHS_Reconciliation_Difference"] = (
        data["HHS_Stock_Change"]
        - data["Expected_HHS_Change"]
    )

    # Data quality summary
    quality = {
        "Original Records": original_count,
        "Valid Records": len(data),
        "Missing Values": missing_values,
        "Duplicate Records": duplicate_records,
        "Invalid Dates": invalid_dates,
        "Negative Values": sum(negative_counts.values()),
        "Negative Counts by Column": negative_counts,
        "Dropped Records": original_count - len(data)
    }

    return data, quality


def calculate_period_kpis(data):

    intake = data["CBP_Intake"].sum()
    transfers = data["CBP_Transfers"].sum()
    discharges = data["HHS_Discharges"].sum()

    return {
        "Total CBP Intake": intake,
        "Total CBP Transfers": transfers,
        "Total HHS Discharges": discharges,
        "Average CBP Custody": data["CBP_Custody"].mean(),
        "Average HHS Care": data["HHS_Care"].mean(),
        "Average Active Backlog": data["Total_Active_Backlog"].mean(),
        "Transfer Efficiency": data["Transfer_Efficiency"].mean(),
        "Discharge Effectiveness": data["Discharge_Effectiveness"].mean(),
        "Pipeline Throughput": (
            discharges / intake * 100
            if intake > 0 else np.nan
        )
    }


def build_monthly_summary(data):

    monthly = data.groupby("Month").agg(
        CBP_Intake=("CBP_Intake", "sum"),
        CBP_Transfers=("CBP_Transfers", "sum"),
        HHS_Discharges=("HHS_Discharges", "sum"),
        CBP_Custody=("CBP_Custody", "mean"),
        HHS_Care=("HHS_Care", "mean"),
        Total_Active_Backlog=("Total_Active_Backlog", "mean"),
        Reporting_Records=("Date", "count")
    ).reset_index()

    monthly["Month"] = (
        monthly["Month"].astype(str)
    )

    monthly["Net_Flow"] = (
        monthly["CBP_Intake"]
        - monthly["HHS_Discharges"]
    )

    monthly["Monthly_Throughput"] = np.where(
        monthly["CBP_Intake"] > 0,
        monthly["HHS_Discharges"]
        / monthly["CBP_Intake"] * 100,
        np.nan
    )

    return monthly


def identify_sustained_patterns(
    data,
    minimum_observations=3
):

    result = data.copy()

    result["Status_Group"] = (
        result["Backlog_Status"]
        != result["Backlog_Status"].shift()
    ).cumsum()

    patterns = result.groupby("Status_Group").agg(
        Start_Date=("Date", "min"),
        End_Date=("Date", "max"),
        Backlog_Status=("Backlog_Status", "first"),
        Reporting_Observations=("Date", "count"),
        Average_Backlog=("Total_Active_Backlog", "mean")
    ).reset_index(drop=True)

    return patterns[
        patterns["Reporting_Observations"]
        >= minimum_observations
    ].reset_index(drop=True)
