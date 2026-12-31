
"""
TradeSphere X - Volatility Forecasting Engine

Uses Random Forest Regression to estimate future
realised volatility from historical market features.

The model predicts volatility, NOT future price direction.

Uses chronological train/test splitting and purges
overlapping training labels at the split boundary.
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ml_engine.feature_engineering import (
    create_market_features,
)


MODEL_FEATURES = [
    "Daily_Return",
    "Volatility_5",
    "Volatility_10",
    "Volatility_20",
    "RSI_14",
    "Momentum_5",
    "Momentum_10",
    "Momentum_20",
    "ATR_Percentage",
    "Volume_Ratio",
    "BB_Width",
    "Price_to_SMA20",
    "SMA20_to_SMA50",
]

TARGET_COLUMN = "Future_Volatility"


def _validate_parameters(
    forecast_horizon: int,
    test_size: float,
    random_state: int,
):
    """Validate forecasting parameters."""

    if (
        not isinstance(forecast_horizon, int)
        or isinstance(forecast_horizon, bool)
        or forecast_horizon < 2
    ):
        raise ValueError(
            "forecast_horizon must be an integer of at least 2."
        )

    if not 0.1 <= test_size <= 0.4:
        raise ValueError(
            "test_size must be between 0.1 and 0.4."
        )

    if (
        not isinstance(random_state, int)
        or isinstance(random_state, bool)
    ):
        raise ValueError(
            "random_state must be an integer."
        )


def _create_future_volatility_target(
    features: pd.DataFrame,
    horizon: int,
) -> pd.Series:
    """
    Calculate annualised realised volatility over the
    next 'horizon' trading observations.

    For a row at time t, the target uses returns from
    t+1 through t+horizon.

    The target is never included as a model input.
    """

    future_returns = pd.concat(
        [
            features["Log_Return"].shift(-step)
            for step in range(1, horizon + 1)
        ],
        axis=1,
    )

    future_volatility = (
        future_returns.std(axis=1, ddof=1)
        * np.sqrt(252)
        * 100
    )

    # Require every future observation to be available.
    future_volatility = future_volatility.where(
        future_returns.notna().all(axis=1)
    )

    return future_volatility


def _prepare_forecasting_dataset(
    data: pd.DataFrame,
    forecast_horizon: int,
):
    """Create features, future target and training dataset."""

    features_data = create_market_features(
        data,
        include_target=False,
    )

    features_data = features_data.copy()

    features_data[TARGET_COLUMN] = (
        _create_future_volatility_target(
            features_data,
            forecast_horizon,
        )
    )

    dataset = features_data.dropna(
        subset=MODEL_FEATURES + [TARGET_COLUMN]
    ).copy()

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    dataset = dataset.dropna(
        subset=MODEL_FEATURES + [TARGET_COLUMN]
    )

    if len(dataset) < 100:
        raise ValueError(
            "Insufficient training observations. "
            f"Available: {len(dataset)}. "
            "At least 100 valid observations are required. "
            "Try a longer historical period."
        )

    return features_data, dataset


def forecast_volatility(
    data: pd.DataFrame,
    forecast_horizon: int = 5,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """
    Train and evaluate a Random Forest volatility model.

    Parameters
    ----------
    data : pandas.DataFrame
        Historical OHLCV stock data.

    forecast_horizon : int
        Number of future trading observations used
        to calculate realised volatility.

    test_size : float
        Chronological test-set proportion.

    random_state : int
        Reproducibility seed.

    Returns
    -------
    dict
        Model, metrics, predictions, feature importance,
        latest volatility forecast and evaluation data.

    Forecast units
    --------------
    Annualised volatility in percentage points.
    """

    _validate_parameters(
        forecast_horizon,
        test_size,
        random_state,
    )

    # --------------------------------------------------
    # 1. Prepare features and target
    # --------------------------------------------------

    features_data, dataset = (
        _prepare_forecasting_dataset(
            data,
            forecast_horizon,
        )
    )

    X = dataset[MODEL_FEATURES]

    y = dataset[TARGET_COLUMN]

    # --------------------------------------------------
    # 2. Chronological train/test split
    # --------------------------------------------------

    split_index = int(
        len(dataset) * (1 - test_size)
    )

    # Purge the last forecast_horizon training rows.
    # Their future-return target windows could overlap
    # with the beginning of the test period.

    train_end = split_index - forecast_horizon

    if train_end < 50:
        raise ValueError(
            "Insufficient training observations after "
            "purging overlapping target windows. "
            "Use more historical data."
        )

    X_train = X.iloc[:train_end]

    y_train = y.iloc[:train_end]

    X_test = X.iloc[split_index:]

    y_test = y.iloc[split_index:]

    if len(X_test) < 10:
        raise ValueError(
            "Insufficient test observations. "
            "Use more historical data."
        )

    # --------------------------------------------------
    # 3. Build Random Forest model
    # --------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=random_state,
        n_jobs=-1,
    )

    # --------------------------------------------------
    # 4. Train model
    # --------------------------------------------------

    model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------
    # 5. Test-set predictions
    # --------------------------------------------------

    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    # Historical volatility baseline.
    # This is a simple benchmark, not a trained model.

    baseline_predictions = dataset.loc[
        X_test.index,
        "Volatility_20",
    ]

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions,
    )

    # --------------------------------------------------
    # 6. Feature importance
    # --------------------------------------------------

    feature_importance = pd.DataFrame({
        "Feature": MODEL_FEATURES,
        "Importance": model.feature_importances_,
    }).sort_values(
        by="Importance",
        ascending=False,
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 7. Predict current/latest volatility
    # --------------------------------------------------

    latest_features = features_data.dropna(
        subset=MODEL_FEATURES
    )

    if latest_features.empty:
        raise ValueError(
            "No valid latest observations available."
        )

    latest_row = latest_features.iloc[[-1]]

    latest_prediction = float(
        model.predict(
            latest_row[MODEL_FEATURES]
        )[0]
    )

    # --------------------------------------------------
    # 8. Prepare test predictions
    # --------------------------------------------------

    prediction_results = pd.DataFrame({
        "Date": dataset.loc[X_test.index, "Date"].values,
        "Actual_Volatility": y_test.values,
        "Predicted_Volatility": predictions,
        "Historical_Baseline": baseline_predictions.values,
    })

    # --------------------------------------------------
    # 9. Return complete report
    # --------------------------------------------------

    return {
        "model": model,

        "metrics": {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "Baseline_MAE": float(baseline_mae),
            "Test_Observations": int(len(X_test)),
            "Training_Observations": int(len(X_train)),
        },

        "latest_forecast": latest_prediction,

        "forecast_horizon": forecast_horizon,

        "feature_importance": feature_importance,

        "predictions": prediction_results,

        "model_features": MODEL_FEATURES.copy(),

        "evaluation_dataset": dataset.copy(),

        "training_end_date": str(
            dataset.iloc[train_end - 1]["Date"]
        ),

        "test_start_date": str(
            dataset.iloc[split_index]["Date"]
        ),
    }
