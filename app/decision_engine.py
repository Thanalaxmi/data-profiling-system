import numpy as np

def decide_actions(report):
    actions = {}
    total_rows = report["rows"]

    # 🔍 Missing Values
    for col, val in report["missing_values"].items():
        percent = val["percentage"]

        if percent == 0:
            continue

        # 🟢 Low missing
        if percent < 10:
            actions[col] = {"method": "rule", "action": "mean_impute"}

        # 🟡 Medium missing
        elif percent <= 30:
            actions[col] = {"method": "rule", "action": "median_impute"}

        # 🔥 Higher missing → AI
        elif percent <= 60:
            actions[col] = {"method": "ai", "action": "knn_impute"}

        # 🔴 Too high
        else:
            actions[col] = {"method": "rule", "action": "drop_column"}

    # 🔥 Outlier Handling
    for col, count in report["outliers"].items():

        if total_rows == 0 or count == 0:
            continue

        percent = (count / total_rows) * 100

        # 🟢 Few outliers
        if percent < 5:
            actions[col] = {"method": "rule", "action": "remove_outliers"}

        # 🟡 Moderate
        elif percent <= 15:
            actions[col] = {"method": "rule", "action": "cap_outliers"}

        # 🔥 Many outliers → AI models
        elif percent <= 40:
            actions[col] = {"method": "ai", "action": "isolation_forest"}

        else:
            actions[col] = {"method": "ai", "action": "dbscan_outliers"}

    # 🔍 Duplicates
    if report["duplicates"] > 0:
        actions["__global__"] = {"method": "rule", "action": "drop_duplicates"}

    return actions