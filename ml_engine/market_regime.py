
"""
TradeSphere X - Market Regime Detection Engine

Uses K-Means clustering to identify different
market behaviour regimes from historical stock data.

Regimes are statistically discovered clusters.
They are not guaranteed bullish/bearish predictions.
"""

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from ml_engine.feature_engineering import (
    create_market_features,
)


REGIME_FEATURES = [
    "Daily_Return",
    "Volatility_20",
    "RSI_14",
    "Price_to_SMA20",
    "SMA20_to_SMA50",
    "Momentum_10",
    "ATR_Percentage",
]


def _validate_parameters(
    n_clusters: int,
    random_state: int,
):
    """Validate model parameters."""

    if not isinstance(n_clusters, int) or isinstance(
        n_clusters, bool
    ):
        raise ValueError(
            "n_clusters must be an integer."
        )

    if n_clusters < 2:
        raise ValueError(
            "n_clusters must be at least 2."
        )

    if not isinstance(random_state, int) or isinstance(
        random_state, bool
    ):
        raise ValueError(
            "random_state must be an integer."
        )


def _prepare_regime_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Prepare valid features for clustering."""

    missing = [
        feature
        for feature in REGIME_FEATURES
        if feature not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    features = data[
        REGIME_FEATURES
    ].copy()

    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    features = features.dropna()

    if len(features) < 30:
        raise ValueError(
            "At least 30 valid observations are required."
        )

    return features


def _describe_regimes(
    clustered_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create descriptive statistics for each cluster.

    Interpretations are based on observed cluster
    characteristics, not investment recommendations.
    """

    summary = (
        clustered_data.groupby("Regime")
        .agg(
            Observations=("Regime", "size"),
            Average_Return=("Daily_Return", "mean"),
            Average_Volatility=("Volatility_20", "mean"),
            Average_RSI=("RSI_14", "mean"),
            Average_Momentum=("Momentum_10", "mean"),
            Average_ATR=("ATR_Percentage", "mean"),
        )
        .reset_index()
    )

    summary["Return_Percentage"] = (
        summary["Average_Return"] * 100
    )

    summary["Regime_Description"] = "Mixed conditions"

    for index, row in summary.iterrows():

        return_value = row["Return_Percentage"]
        volatility = row["Average_Volatility"]
        momentum = row["Average_Momentum"]

        if return_value > 0 and momentum > 0:
            description = "Positive return and momentum"

        elif return_value < 0 and momentum < 0:
            description = "Negative return and momentum"

        else:
            description = "Mixed or sideways behaviour"

        if volatility > summary[
            "Average_Volatility"
        ].median():
            description += " | Relatively high volatility"
        else:
            description += " | Relatively low volatility"

        summary.at[
            index,
            "Regime_Description"
        ] = description

    return summary


def detect_market_regimes(
    data: pd.DataFrame,
    n_clusters: int = 3,
    random_state: int = 42,
) -> dict:
    """
    Detect market regimes using K-Means clustering.

    Parameters
    ----------
    data : pd.DataFrame
        Historical OHLCV market data.

    n_clusters : int
        Number of clusters to discover.

    random_state : int
        Reproducibility seed.

    Returns
    -------
    dict
        Contains clustered observations, regime summary,
        cluster centres, inertia and model objects.
    """

    _validate_parameters(
        n_clusters,
        random_state,
    )

    # 1. Generate market features.
    features_data = create_market_features(
        data,
        include_target=False,
    )

    # 2. Select valid clustering features.
    features = _prepare_regime_features(
        features_data
    )

    if len(features) < n_clusters:
        raise ValueError(
            "Number of observations must be greater "
            "than or equal to n_clusters."
        )

    # 3. Standardise the data.
    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        features
    )

    # 4. Train K-Means.
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )

    cluster_labels = model.fit_predict(
        scaled_features
    )

    # 5. Attach cluster labels.
    clustered_data = features_data.loc[
        features.index
    ].copy()

    clustered_data["Regime"] = cluster_labels

    # 6. Generate regime statistics.
    regime_summary = _describe_regimes(
        clustered_data
    )

    # 7. Prepare cluster centres in original units.
    centres = pd.DataFrame(
        scaler.inverse_transform(
            model.cluster_centers_
        ),
        columns=REGIME_FEATURES,
    )

    centres.insert(
        0,
        "Regime",
        range(n_clusters),
    )

    return {
        "data": clustered_data,
        "regime_summary": regime_summary,
        "cluster_centres": centres,
        "inertia": float(model.inertia_),
        "model": model,
        "scaler": scaler,
        "features_used": REGIME_FEATURES.copy(),
    }
