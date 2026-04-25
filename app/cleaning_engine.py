import pandas as pd
import numpy as np

from sklearn.impute import KNNImputer
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler


def clean_data(df, actions):
    df_clean = df.copy()

    # 🔁 Global actions
    if "__global__" in actions:
        if actions["__global__"]["action"] == "drop_duplicates":
            df_clean = df_clean.drop_duplicates()

    for col, decision in actions.items():

        if col == "__global__":
            continue

        if col not in df_clean.columns:
            continue

        # 🔥 Mean Imputation
        if decision["action"] == "mean_impute":
            if df_clean[col].dtype != 'object':
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())

        # 🔥 Median Imputation (NEW)
        elif decision["action"] == "median_impute":
            if df_clean[col].dtype != 'object':
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

        # 🤖 KNN Imputation
        elif decision["action"] == "knn_impute":
            numeric_cols = df_clean.select_dtypes(include=np.number)

            if not numeric_cols.empty:
                imputer = KNNImputer(n_neighbors=3)
                df_clean[numeric_cols.columns] = imputer.fit_transform(numeric_cols)

        # ❌ Drop column
        elif decision["action"] == "drop_column":
            df_clean = df_clean.drop(columns=[col])

        # ⚠️ IQR Outlier Removal
        elif decision["action"] == "remove_outliers":
            if df_clean[col].dtype != 'object':
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1

                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR

                df_clean = df_clean[
                    (df_clean[col] >= lower) & (df_clean[col] <= upper)
                ]

        # 🤖 Isolation Forest (NEW 🔥)
        elif decision["action"] == "isolation_forest":
            numeric_cols = df_clean.select_dtypes(include=np.number)

            if not numeric_cols.empty:
                iso = IsolationForest(contamination=0.05, random_state=42)
                preds = iso.fit_predict(numeric_cols)

                df_clean = df_clean[preds == 1]

        # 🤖 DBSCAN Outlier Removal (NEW 🔥)
        elif decision["action"] == "dbscan_outliers":
            numeric_cols = df_clean.select_dtypes(include=np.number)

            if not numeric_cols.empty:
                scaler = StandardScaler()
                scaled = scaler.fit_transform(numeric_cols)

                db = DBSCAN(eps=2, min_samples=5)
                labels = db.fit_predict(scaled)

                df_clean = df_clean[labels != -1]

    return df_clean