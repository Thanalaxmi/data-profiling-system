from app.llm_engine import ask_llm


def generate_summary(before_report, after_report, actions, df_sample):

    # 🔥 Extract important info only
    small_before = {
        "missing": before_report.get("missing_values", {}),
        "outliers": before_report.get("outliers", {}),
        "duplicates": before_report.get("duplicates", 0)
    }

    small_after = {
        "missing": after_report.get("missing_values", {}),
        "outliers": after_report.get("outliers", {}),
        "duplicates": after_report.get("duplicates", 0)
    }

    # 🔥 Dataset understanding (VERY IMPORTANT)
    columns = list(df_sample.columns)
    sample_data = df_sample.head(5).to_dict()

    prompt = f"""
You are a data analyst.

Dataset columns:
{columns}

Sample data:
{sample_data}

Cleaning summary:

Before:
{small_before}

Actions:
{actions}

After:
{small_after}

Tasks:
1. What is this dataset about?
2. Where can this dataset be used?
3. What problems were found?
4. What cleaning was done?
5. What improved after cleaning?

Rules:
- Use ONLY given data
- Do NOT assume anything extra
- Keep answer SHORT
- Max 6 bullet points
"""

    return ask_llm(prompt)