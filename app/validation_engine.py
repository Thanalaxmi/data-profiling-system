def validate_data(df):
    validation = {}

    # 🔍 Remaining issues
    validation["null_values_remaining"] = int(df.isnull().sum().sum())
    validation["duplicates_remaining"] = int(df.duplicated().sum())
    validation["rows"] = int(df.shape[0])
    validation["columns"] = int(df.shape[1])

    # 🎯 Final status
    if validation["null_values_remaining"] == 0 and validation["duplicates_remaining"] == 0:
        validation["status"] = "clean"
    else:
        validation["status"] = "needs_review"

    return validation