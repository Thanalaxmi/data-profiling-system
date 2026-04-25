import pandas as pd
import numpy as np


# 🔍 Type Mismatch Detection (Improved)
def detect_type_mismatch(df: pd.DataFrame):
    mismatches = {}

    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                converted = pd.to_numeric(df[col], errors='coerce')

                original_non_null = df[col].notnull().sum()
                converted_non_null = converted.notnull().sum()

                # If most values convert → likely mismatch
                if original_non_null > 0 and converted_non_null > 0.8 * original_non_null:
                    mismatches[col] = "Possible numeric stored as string"

            except Exception:
                continue

    return mismatches


# 🧠 Data Quality Score (Improved)
def data_quality_score(report):
    score = 100

    total_missing_percent = sum(
        v["percentage"] for v in report["missing_values"].values()
    )

    if total_missing_percent > 30:
        score -= 25
    elif total_missing_percent > 10:
        score -= 10

    if report["duplicates"] > 0:
        score -= 10

    total_outliers = sum(report["outliers"].values())
    if total_outliers > 0:
        score -= 10

    return max(score, 0)


# 🚀 Main Profiling Function
def profile_data(df: pd.DataFrame):

    # 🛡️ Safety check
    if df is None or df.empty:
        return {"error": "Empty dataset"}

    report = {}

    # 📊 Basic Info
    report["rows"] = int(df.shape[0])
    report["columns"] = int(df.shape[1])

    # ❗ Missing Values
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100

    report["missing_values"] = {
        col: {
            "count": int(missing[col]),
            "percentage": float(round(missing_percent[col], 2))
        }
        for col in df.columns
    }

    # 🔁 Duplicates
    report["duplicates"] = int(df.duplicated().sum())

    # 🧾 Data Types
    report["data_types"] = {
        col: str(df[col].dtype) for col in df.columns
    }

    # ⚠️ Outlier Detection (Optimized)
    outliers = {}
    numeric_df = df.select_dtypes(include=np.number)

    if not numeric_df.empty:
        Q1 = numeric_df.quantile(0.25)
        Q3 = numeric_df.quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        for col in numeric_df.columns:
            count = ((numeric_df[col] < lower[col]) |
                     (numeric_df[col] > upper[col])).sum()
            outliers[col] = int(count)

    report["outliers"] = outliers

    # 📈 Summary Statistics (Better)
    try:
        report["summary_statistics"] = (
            df.describe(include='all')
            .fillna("")
            .to_dict()
        )
    except Exception:
        report["summary_statistics"] = {}

    # 🔢 Unique Values
    report["unique_values"] = {
        col: int(df[col].nunique()) for col in df.columns
    }

    # 📉 Skewness
    skewness = numeric_df.skew()

    report["skewness"] = {
        col: float(round(skewness[col], 2))
        for col in skewness.index
    }

    # 🧠 Type Mismatch
    report["type_mismatches"] = detect_type_mismatch(df)

    # 🏆 Data Quality Score
    report["data_quality_score"] = data_quality_score(report)

    return report