
"""
TradeSphere X - ML Anomaly Detection Engine

Purpose:
    Detect unusual stock-market behaviour using Isolation Forest.

Important:
    An anomaly is an unusual statistical observation, not proof of
    market manipulation, insider trading, or a future price movement.
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

from ml_engine.data_preparation import prepare_ohlcv_data
from ml_engine.feature_engineering import create_market_features


ANOMALY_FEATURES = [
    "Daily_Return",
    "Volatility_20",
    "RSI_14",
    "Volume_Ratio",
    "ATR_Percentage",
    "High_Low_Range",
    "Momentum_5",
    "BB_Width",
    "Price_to_SMA20",
]


def _validate_parameters(contamination, random_state):
    """Validate Isolation Forest parameters."""

    if not isinstance(contamination, (int, float)):
        raise TypeError("Contamination must be a numeric value.")

    if not 0 < contamination <= 0.5:
        raise ValueError("Contamination must be greater than 0 and at most 0.5.")

    if not isinstance(random_state, int):
        raise TypeError("Random state must be an integer.")


def _prepare_anomaly_dataset(data):
    """Prepare clean market features for anomaly detection."""

    clean_data = prepare_ohlcv_data(data)

    features = create_market_features(clean_data)

    missing_features = [
        column
        for column in ANOMALY_FEATURES
        if column not in features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required anomaly features: {missing_features}"
        )

    available_columns = ["Date", "Close"] + ANOMALY_FEATURES

    dataset = features[available_columns].copy()

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan
    )

    dataset = dataset.dropna(
        subset=ANOMALY_FEATURES
    ).reset_index(drop=True)

    if len(dataset) < 50:
        raise ValueError(
            "At least 50 valid observations are required "
            "for anomaly detection."
        )

    return dataset


def detect_market_anomalies(
    data,
    contamination=0.03,
    random_state=42
):
    """
    Detect unusual market observations using Isolation Forest.

    Parameters
    ----------
    data : pandas.DataFrame
        Historical OHLCV market data.

    contamination : float
        Expected proportion of anomalies.
        Default is 3%.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Contains anomaly results, summary, model and latest observation.
    """

    _validate_parameters(
        contamination,
        random_state
    )

    dataset = _prepare_anomaly_dataset(data)

    X = dataset[ANOMALY_FEATURES].copy()

    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X)

    predictions = model.predict(X)

    # Higher scores indicate more unusual observations.
    anomaly_scores = -model.decision_function(X)

    results = dataset.copy()

    results["Anomaly"] = predictions
    results["Anomaly_Score"] = anomaly_scores

    # Convert anomaly scores into percentile ranks.
    results["Anomaly_Percentile"] = (
        results["Anomaly_Score"]
        .rank(pct=True) * 100
    )

    results["Anomaly_Status"] = np.where(
        results["Anomaly"] == -1,
        "Anomaly",
        "Normal"
    )

    def classify_severity(row):
        if row["Anomaly"] != -1:
            return "Normal"

        percentile = row["Anomaly_Percentile"]

        if percentile >= 99:
            return "Extreme"

        if percentile >= 97:
            return "High"

        return "Moderate"

    results["Anomaly_Severity"] = results.apply(
        classify_severity,
        axis=1
    )

    anomaly_records = (
        results[results["Anomaly"] == -1]
        .sort_values("Anomaly_Score", ascending=False)
        .reset_index(drop=True)
    )

    total_observations = len(results)
    total_anomalies = len(anomaly_records)

    anomaly_percentage = (
        total_anomalies / total_observations
    ) * 100

    severity_summary = (
        anomaly_records["Anomaly_Severity"]
        .value_counts()
        .reindex(
            ["Extreme", "High", "Moderate"],
            fill_value=0
        )
        .rename_axis("Severity")
        .reset_index(name="Count")
    )

    summary = {
        "total_observations": total_observations,
        "total_anomalies": total_anomalies,
        "normal_observations": total_observations - total_anomalies,
        "anomaly_percentage": round(anomaly_percentage, 2),
        "contamination": contamination,
        "severity_summary": severity_summary,
    }

    latest_observation = results.iloc[-1].to_dict()

    return {
        "data": results,
        "anomalies": anomaly_records,
        "summary": summary,
        "latest_observation": latest_observation,
        "model": model,
        "features_used": ANOMALY_FEATURES.copy(),
    }
