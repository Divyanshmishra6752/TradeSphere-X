
import numpy as np
import pandas as pd


# ==========================================================
# 1. INPUT VALIDATION
# ==========================================================

def validate_credit_risk_inputs(financial_data):

    if not isinstance(financial_data, dict):
        raise TypeError("Financial data must be a dictionary.")

    required_fields = [
        "total_debt",
        "total_assets",
        "total_equity",
        "current_assets",
        "current_liabilities",
        "ebit",
        "interest_expense",
        "operating_cash_flow"
    ]

    missing = [
        field for field in required_fields
        if field not in financial_data
    ]

    if missing:
        raise ValueError(
            f"Missing financial fields: {', '.join(missing)}"
        )

    for field in required_fields:

        value = financial_data[field]

        if (
            value is None
            or not np.isscalar(value)
            or not np.isfinite(value)
        ):
            raise ValueError(
                f"{field} must contain a finite numerical value."
            )

        if value < 0 and field not in [
            "ebit",
            "operating_cash_flow"
        ]:
            raise ValueError(
                f"{field} cannot be negative."
            )


# ==========================================================
# 2. FINANCIAL RATIO CALCULATIONS
# ==========================================================

def calculate_debt_to_equity(total_debt, total_equity):

    if total_equity <= 0:
        return np.inf

    return total_debt / total_equity


def calculate_interest_coverage(ebit, interest_expense):

    if interest_expense == 0:
        return np.inf if ebit > 0 else 0.0

    return ebit / interest_expense


def calculate_current_ratio(current_assets, current_liabilities):

    if current_liabilities == 0:
        return np.inf

    return current_assets / current_liabilities


def calculate_debt_to_assets(total_debt, total_assets):

    if total_assets <= 0:
        return np.inf

    return total_debt / total_assets


def calculate_cash_flow_to_debt(
    operating_cash_flow,
    total_debt
):

    if total_debt == 0:
        return np.inf if operating_cash_flow > 0 else 0.0

    return operating_cash_flow / total_debt


# ==========================================================
# 3. INDIVIDUAL METRIC SCORING
# ==========================================================

def calculate_credit_metric_scores(metrics):

    scores = {}
    warnings = {}

    # Debt-to-Equity

    value = metrics["Debt-to-Equity"]

    if value <= 0.5:
        score = 20
        warning = None
    elif value <= 1:
        score = 15
        warning = None
    elif value <= 2:
        score = 8
        warning = None
    else:
        score = 0
        warning = "High debt relative to equity."

    scores["Debt-to-Equity"] = score
    warnings["Debt-to-Equity"] = warning

    # Interest Coverage

    value = metrics["Interest Coverage"]

    if value >= 5:
        score = 20
        warning = None
    elif value >= 3:
        score = 15
        warning = None
    elif value >= 1.5:
        score = 8
        warning = None
    else:
        score = 0
        warning = "Weak interest servicing capacity."

    scores["Interest Coverage"] = score
    warnings["Interest Coverage"] = warning

    # Current Ratio

    value = metrics["Current Ratio"]

    if value >= 2:
        score = 20
        warning = None
    elif value >= 1.5:
        score = 15
        warning = None
    elif value >= 1:
        score = 8
        warning = None
    else:
        score = 0
        warning = "Weak short-term liquidity."

    scores["Current Ratio"] = score
    warnings["Current Ratio"] = warning

    # Debt-to-Assets

    value = metrics["Debt-to-Assets"]

    if value <= 0.3:
        score = 20
        warning = None
    elif value <= 0.5:
        score = 15
        warning = None
    elif value <= 0.7:
        score = 8
        warning = None
    else:
        score = 0
        warning = "High proportion of debt-funded assets."

    scores["Debt-to-Assets"] = score
    warnings["Debt-to-Assets"] = warning

    # Cash Flow to Debt

    value = metrics["Cash Flow to Debt"]

    if value >= 0.5:
        score = 20
        warning = None
    elif value >= 0.3:
        score = 15
        warning = None
    elif value >= 0.1:
        score = 8
        warning = None
    else:
        score = 0
        warning = "Weak operating cash flow relative to debt."

    scores["Cash Flow to Debt"] = score
    warnings["Cash Flow to Debt"] = warning

    return {
        "scores": scores,
        "warnings": warnings
    }


# ==========================================================
# 4. FINANCIAL RISK CLASSIFICATION
# ==========================================================

def classify_credit_risk(metrics):

    metric_result = calculate_credit_metric_scores(metrics)

    component_scores = metric_result["scores"]

    score = sum(component_scores.values())

    warnings = [
        warning
        for warning in metric_result["warnings"].values()
        if warning is not None
    ]

    if score >= 80:
        classification = "Strong Financial Quality"

    elif score >= 60:
        classification = "Moderate Financial Quality"

    elif score >= 40:
        classification = "Elevated Financial Risk"

    else:
        classification = "High Financial Risk"

    return {
        "Score": score,
        "Classification": classification,
        "Warnings": warnings,
        "Component Scores": component_scores
    }


# ==========================================================
# 5. GENERATE INDIVIDUAL CREDIT RISK REPORT
# ==========================================================

def generate_credit_risk_report(financial_data):

    validate_credit_risk_inputs(financial_data)

    metrics = {
        "Debt-to-Equity": calculate_debt_to_equity(
            financial_data["total_debt"],
            financial_data["total_equity"]
        ),

        "Interest Coverage": calculate_interest_coverage(
            financial_data["ebit"],
            financial_data["interest_expense"]
        ),

        "Current Ratio": calculate_current_ratio(
            financial_data["current_assets"],
            financial_data["current_liabilities"]
        ),

        "Debt-to-Assets": calculate_debt_to_assets(
            financial_data["total_debt"],
            financial_data["total_assets"]
        ),

        "Cash Flow to Debt": calculate_cash_flow_to_debt(
            financial_data["operating_cash_flow"],
            financial_data["total_debt"]
        )
    }

    risk_assessment = classify_credit_risk(metrics)

    component_scores = risk_assessment["Component Scores"]

    metric_warnings = calculate_credit_metric_scores(
        metrics
    )["warnings"]

    metrics_df = pd.DataFrame([
        {
            "Metric": name,
            "Value": value,
            "Score": component_scores[name],
            "Maximum Score": 20,
            "Warning": metric_warnings[name] or ""
        }
        for name, value in metrics.items()
    ])

    component_scores_df = pd.DataFrame([
        {
            "Financial Metric": name,
            "Score": score,
            "Maximum Score": 20,
            "Score Percentage": score / 20 * 100
        }
        for name, score in component_scores.items()
    ])

    return {
        "metrics": metrics,
        "metrics_table": metrics_df,
        "component_scores": component_scores,
        "component_scores_table": component_scores_df,
        "score": risk_assessment["Score"],
        "classification": risk_assessment["Classification"],
        "warnings": risk_assessment["Warnings"],

        "assumptions": {
            "Scoring Method": "Rule-based financial ratio scoring",
            "Maximum Score": 100,
            "Metric Weight": (
                "Each of the five financial metrics contributes "
                "a maximum of 20 points."
            ),
            "Purpose": "Preliminary financial health screening",
            "Limitations": (
                "Not a credit rating or investment recommendation. "
                "Industry-specific differences are not adjusted."
            )
        }
    }


# ==========================================================
# 6. HISTORICAL INPUT VALIDATION
# ==========================================================

def validate_historical_credit_risk_inputs(historical_data):

    if not isinstance(historical_data, dict):
        raise TypeError("Historical data must be a dictionary.")

    if not historical_data:
        raise ValueError("Historical data cannot be empty.")

    for year, financial_data in historical_data.items():

        if not isinstance(year, (str, int)):
            raise ValueError(
                "Each financial year must be a string or integer."
            )

        if not str(year).strip():
            raise ValueError("Financial year cannot be empty.")

        validate_credit_risk_inputs(financial_data)

    if len(historical_data) < 2:
        raise ValueError(
            "At least two financial years are required "
            "for historical analysis."
        )


# ==========================================================
# 7. GENERATE HISTORICAL CREDIT RISK REPORT
# ==========================================================

def generate_historical_credit_risk_report(historical_data):

    validate_historical_credit_risk_inputs(historical_data)

    def year_sort_key(item):

        year = item[0]

        try:
            return (
                0,
                int(str(year).replace("FY", "").strip())
            )
        except ValueError:
            return (1, str(year))

    sorted_data = dict(
        sorted(historical_data.items(), key=year_sort_key)
    )

    yearly_reports = {}
    historical_rows = []

    for year, financial_data in sorted_data.items():

        report = generate_credit_risk_report(financial_data)

        yearly_reports[str(year)] = report

        row = {
            "Year": str(year),
            "Financial Quality Score": report["score"],
            "Classification": report["classification"]
        }

        row.update(report["metrics"])
        historical_rows.append(row)

    historical_df = pd.DataFrame(historical_rows)

    score_trend = historical_df[
        [
            "Year",
            "Financial Quality Score",
            "Classification"
        ]
    ].copy()

    score_trend["Score Change"] = (
        score_trend["Financial Quality Score"].diff()
    )

    metric_columns = [
        "Debt-to-Equity",
        "Interest Coverage",
        "Current Ratio",
        "Debt-to-Assets",
        "Cash Flow to Debt"
    ]

    metric_trends = historical_df[
        ["Year"] + metric_columns
    ].copy()

    component_rows = []

    for year, report in yearly_reports.items():

        for metric, score in report["component_scores"].items():

            component_rows.append({
                "Year": year,
                "Financial Metric": metric,
                "Score": score,
                "Maximum Score": 20
            })

    component_score_trend = pd.DataFrame(component_rows)

    first_score = historical_df[
        "Financial Quality Score"
    ].iloc[0]

    latest_score = historical_df[
        "Financial Quality Score"
    ].iloc[-1]

    score_change = latest_score - first_score

    if score_change > 0:
        overall_direction = "Improving"
    elif score_change < 0:
        overall_direction = "Deteriorating"
    else:
        overall_direction = "Unchanged"

    classification_history = historical_df[
        ["Year", "Classification"]
    ].copy()

    summary = {
        "Number of Years Analysed": len(historical_df),
        "First Year": historical_df["Year"].iloc[0],
        "Latest Year": historical_df["Year"].iloc[-1],
        "First Year Score": int(first_score),
        "Latest Year Score": int(latest_score),
        "Score Change": int(score_change),
        "Overall Direction": overall_direction,
        "Latest Classification": historical_df[
            "Classification"
        ].iloc[-1],
        "Highest Historical Score": int(
            historical_df["Financial Quality Score"].max()
        ),
        "Lowest Historical Score": int(
            historical_df["Financial Quality Score"].min()
        )
    }

    return {
        "historical_data": historical_df,
        "yearly_reports": yearly_reports,
        "score_trend": score_trend,
        "metric_trends": metric_trends,
        "component_score_trend": component_score_trend,
        "classification_history": classification_history,
        "summary": summary,

        "assumptions": {
            "Analysis Method": (
                "Each financial year is independently evaluated "
                "using the existing credit risk scoring model."
            ),
            "Score Comparison": (
                "Historical score changes indicate changes in "
                "the calculated financial quality score."
            ),
            "Limitations": (
                "The scoring thresholds are unchanged across years. "
                "Industry differences, accounting restatements and "
                "changes in reporting standards are not adjusted."
            )
        }
    }


# ==========================================================
# 8. FINANCIAL QUALITY COMPARISON INPUT VALIDATION
# ==========================================================

def validate_credit_risk_comparison_inputs(companies_data):

    if not isinstance(companies_data, dict):
        raise TypeError(
            "Companies data must be a dictionary."
        )

    if len(companies_data) < 2:
        raise ValueError(
            "At least two companies are required for comparison."
        )

    for company_name, financial_data in companies_data.items():

        if not isinstance(company_name, str):
            raise ValueError(
                "Company names must be strings."
            )

        if not company_name.strip():
            raise ValueError(
                "Company names cannot be empty."
            )

        validate_credit_risk_inputs(financial_data)


# ==========================================================
# 9. GENERATE FINANCIAL QUALITY COMPARISON REPORT
# ==========================================================

def generate_credit_risk_comparison_report(companies_data):

    validate_credit_risk_comparison_inputs(companies_data)

    company_reports = {}
    comparison_rows = []
    metric_rows = []
    component_rows = []

    for company_name, financial_data in companies_data.items():

        report = generate_credit_risk_report(financial_data)

        company_reports[company_name] = report

        # Overall company comparison

        comparison_rows.append({
            "Company": company_name,
            "Financial Quality Score": report["score"],
            "Classification": report["classification"],
            "Debt-to-Equity": report["metrics"]["Debt-to-Equity"],
            "Interest Coverage": report["metrics"]["Interest Coverage"],
            "Current Ratio": report["metrics"]["Current Ratio"],
            "Debt-to-Assets": report["metrics"]["Debt-to-Assets"],
            "Cash Flow to Debt": report["metrics"]["Cash Flow to Debt"],
            "Number of Warnings": len(report["warnings"])
        })

        # Individual financial metrics

        for metric, value in report["metrics"].items():

            metric_rows.append({
                "Company": company_name,
                "Metric": metric,
                "Value": value,
                "Score": report["component_scores"][metric]
            })

        # Component scores

        for metric, score in report["component_scores"].items():

            component_rows.append({
                "Company": company_name,
                "Financial Metric": metric,
                "Score": score,
                "Maximum Score": 20
            })

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_df = comparison_df.sort_values(
        by="Financial Quality Score",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    comparison_df.insert(
        0,
        "Rank",
        range(1, len(comparison_df) + 1)
    )

    metric_comparison_df = pd.DataFrame(metric_rows)

    component_scores_df = pd.DataFrame(component_rows)

    # Identify highest and lowest scores

    best_company = comparison_df.iloc[0]["Company"]
    weakest_company = comparison_df.iloc[-1]["Company"]

    score_values = comparison_df[
        "Financial Quality Score"
    ]

    summary = {
        "Companies Analysed": len(comparison_df),
        "Best Financial Quality": best_company,
        "Lowest Financial Quality": weakest_company,
        "Highest Score": int(score_values.max()),
        "Lowest Score": int(score_values.min()),
        "Average Financial Quality Score": round(
            float(score_values.mean()), 2
        ),
        "Score Difference": int(
            score_values.max() - score_values.min()
        )
    }

    return {
        "comparison_table": comparison_df,
        "metric_comparison_table": metric_comparison_df,
        "component_scores_table": component_scores_df,
        "company_reports": company_reports,
        "summary": summary,

        "assumptions": {
            "Comparison Method": (
                "Companies are independently evaluated using "
                "the existing 100-point financial quality model."
            ),
            "Ranking Method": (
                "Companies are ranked by total financial quality "
                "score in descending order."
            ),
            "Equal Weighting": (
                "All five financial metrics have equal maximum "
                "weights of 20 points."
            ),
            "Limitations": (
                "Industry-specific differences are not adjusted. "
                "Comparisons between companies from different "
                "industries may therefore be misleading. "
                "This is a screening tool, not a formal credit rating."
            )
        }
    }
