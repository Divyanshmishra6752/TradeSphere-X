
"""
TradeSphere X - ML Stock Ranking Engine

Uses Random Forest Regression to estimate future stock
returns and rank multiple stocks for research purposes.

Input:
    Dictionary containing ticker symbols and OHLCV DataFrames.

Important:
    - Uses chronological train/test separation.
    - Purges training rows using their actual target end dates.
    - Prevents training target windows from overlapping the test period.
    - Future returns are targets, never input features.
    - Rankings are research outputs, not buy signals.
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


RANKING_FEATURES = [
    "Daily_Return",
    "Volatility_5",
    "Volatility_10",
    "Volatility_20",
    "RSI_14",
    "Momentum_5",
    "Momentum_10",
    "Momentum_20",
    "Momentum_60",
    "ATR_Percentage",
    "Volume_Ratio",
    "BB_Width",
    "BB_Position",
    "Price_to_SMA20",
    "Price_to_SMA50",
    "SMA20_to_SMA50",
]

TARGET_COLUMN = "Future_Return"
TARGET_END_DATE_COLUMN = "Target_End_Date"


def _validate_parameters(
    forecast_horizon: int,
    test_size: float,
    random_state: int,
):
    """Validate stock-ranking parameters."""

    if (
        not isinstance(forecast_horizon, int)
        or isinstance(forecast_horizon, bool)
        or forecast_horizon < 1
    ):
        raise ValueError(
            "forecast_horizon must be a positive integer."
        )

    if (
        not isinstance(test_size, (int, float))
        or isinstance(test_size, bool)
        or not 0.1 <= test_size <= 0.4
    ):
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


def _prepare_stock_dataset(
    ticker: str,
    data: pd.DataFrame,
    forecast_horizon: int,
) -> pd.DataFrame:
    """Create features, future returns and target end dates."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"{ticker}: stock data must be a DataFrame."
        )

    features = create_market_features(
        data,
        include_target=False,
    ).copy()

    features["Date"] = pd.to_datetime(
        features["Date"],
        errors="coerce",
    )

    features = features.dropna(
        subset=["Date"]
    ).sort_values(
        "Date"
    ).reset_index(drop=True)

    # Date on which the future-return target is measured.
    features[TARGET_END_DATE_COLUMN] = (
        features["Date"].shift(-forecast_horizon)
    )

    # Future return after the selected number of observations.
    features[TARGET_COLUMN] = (
        features["Close"].shift(-forecast_horizon)
        / features["Close"]
        - 1
    ) * 100

    features["Ticker"] = ticker.upper()

    return features


def _prepare_universe(
    stock_data: dict,
    forecast_horizon: int,
):
    """Prepare datasets for all supplied stocks."""

    if not isinstance(stock_data, dict) or not stock_data:
        raise ValueError(
            "stock_data must be a non-empty dictionary "
            "of ticker: DataFrame pairs."
        )

    datasets = []
    latest_features = {}
    processed_tickers = set()

    for ticker, data in stock_data.items():

        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError(
                "Every stock must have a valid ticker symbol."
            )

        ticker = ticker.strip().upper()

        if ticker in processed_tickers:
            raise ValueError(
                f"Duplicate ticker after normalization: {ticker}"
            )

        processed_tickers.add(ticker)

        features = _prepare_stock_dataset(
            ticker,
            data,
            forecast_horizon,
        )

        features = features.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        # Keep valid rows for supervised training.
        training_data = features.dropna(
            subset=(
                RANKING_FEATURES
                + [
                    TARGET_COLUMN,
                    TARGET_END_DATE_COLUMN,
                ]
            )
        ).copy()

        if not training_data.empty:
            datasets.append(training_data)

        # Preserve the latest available feature row.
        valid_latest = features.dropna(
            subset=RANKING_FEATURES
        )

        if not valid_latest.empty:
            latest_features[ticker] = (
                valid_latest.iloc[[-1]].copy()
            )

    if not datasets:
        raise ValueError(
            "No valid training observations were found."
        )

    combined = pd.concat(
        datasets,
        ignore_index=True,
    )

    if combined["Ticker"].nunique() < 2:
        raise ValueError(
            "Stock ranking requires at least two valid stocks."
        )

    if len(latest_features) < 2:
        raise ValueError(
            "At least two stocks must have valid latest features."
        )

    return combined, latest_features


def train_stock_ranking_model(
    stock_data: dict,
    forecast_horizon: int = 5,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """
    Train and evaluate a multi-stock ranking model.

    Parameters
    ----------
    stock_data : dict
        Dictionary of ticker symbols and historical OHLCV data.

    forecast_horizon : int
        Number of trading observations ahead for target return.

    test_size : float
        Chronological test-set proportion.

    random_state : int
        Reproducibility seed.

    Returns
    -------
    dict
        Trained model, metrics, stock rankings,
        predictions and feature importance.
    """

    _validate_parameters(
        forecast_horizon,
        test_size,
        random_state,
    )

    # --------------------------------------------------
    # 1. Prepare stock universe
    # --------------------------------------------------

    dataset, latest_features = _prepare_universe(
        stock_data,
        forecast_horizon,
    )

    dataset["Date"] = pd.to_datetime(
        dataset["Date"],
        errors="coerce",
    )

    dataset[TARGET_END_DATE_COLUMN] = pd.to_datetime(
        dataset[TARGET_END_DATE_COLUMN],
        errors="coerce",
    )

    dataset = dataset.dropna(
        subset=["Date", TARGET_END_DATE_COLUMN]
    ).sort_values(
        "Date"
    ).reset_index(drop=True)

    unique_dates = sorted(
        dataset["Date"].unique()
    )

    if len(unique_dates) < 10:
        raise ValueError(
            "Insufficient unique historical dates for "
            "chronological model evaluation."
        )

    # --------------------------------------------------
    # 2. Chronological split
    # --------------------------------------------------

    split_index = int(
        len(unique_dates) * (1 - test_size)
    )

    if split_index <= 0 or split_index >= len(unique_dates):
        raise ValueError(
            "Unable to create a valid chronological split. "
            "Provide more historical data."
        )

    test_start_date = pd.Timestamp(
        unique_dates[split_index]
    )

    # --------------------------------------------------
    # 3. Purge overlapping target windows
    # --------------------------------------------------

    # A training observation is allowed only when its
    # actual target end date is strictly before the test
    # period begins.
    #
    # This works even when individual stocks have
    # different or missing trading dates.

    train_data = dataset.loc[
        dataset[TARGET_END_DATE_COLUMN] < test_start_date
    ].copy()

    test_data = dataset.loc[
        dataset["Date"] >= test_start_date
    ].copy()

    if train_data.empty or test_data.empty:
        raise ValueError(
            "Insufficient observations after chronological "
            "splitting and target-window purging."
        )

    # Explicitly verify that training targets do not
    # extend into or beyond the test period.
    if (
        train_data[TARGET_END_DATE_COLUMN].max()
        >= test_start_date
    ):
        raise RuntimeError(
            "Target-window overlap detected. "
            "Training data must end before the test period."
        )

    if len(train_data) < 100:
        raise ValueError(
            "Insufficient training observations after purging. "
            "Use more stocks or a longer historical period."
        )

    if len(test_data) < 20:
        raise ValueError(
            "Insufficient test observations. "
            "Use more stocks or a longer historical period."
        )

    # --------------------------------------------------
    # 4. Prepare model inputs
    # --------------------------------------------------

    X_train = train_data[RANKING_FEATURES]
    y_train = train_data[TARGET_COLUMN]

    X_test = test_data[RANKING_FEATURES]
    y_test = test_data[TARGET_COLUMN]

    # --------------------------------------------------
    # 5. Train Random Forest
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

    model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------
    # 6. Evaluate on unseen historical observations
    # --------------------------------------------------

    test_predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        test_predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            test_predictions,
        )
    )

    r2 = r2_score(
        y_test,
        test_predictions,
    )

    # --------------------------------------------------
    # 7. Feature importance
    # --------------------------------------------------

    feature_importance = pd.DataFrame({
        "Feature": RANKING_FEATURES,
        "Importance": model.feature_importances_,
    }).sort_values(
        "Importance",
        ascending=False,
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 8. Predict latest observations for each stock
    # --------------------------------------------------

    ranking_records = []

    for ticker, latest_row in latest_features.items():

        prediction = float(
            model.predict(
                latest_row[RANKING_FEATURES]
            )[0]
        )

        ranking_records.append({
            "Ticker": ticker,
            "Date": latest_row.iloc[0]["Date"],
            "Predicted_Return_Percentage": prediction,
        })

    rankings = pd.DataFrame(
        ranking_records
    )

    rankings = rankings.sort_values(
        "Predicted_Return_Percentage",
        ascending=False,
    ).reset_index(drop=True)

    rankings["Rank"] = (
        np.arange(len(rankings)) + 1
    )

    # --------------------------------------------------
    # 9. Test prediction report
    # --------------------------------------------------

    prediction_report = test_data[
        [
            "Date",
            "Ticker",
            TARGET_COLUMN,
        ]
    ].copy()

    prediction_report["Predicted_Return"] = (
        test_predictions
    )

    prediction_report = prediction_report.rename(
        columns={
            TARGET_COLUMN: "Actual_Return"
        }
    )

    # --------------------------------------------------
    # 10. Return complete report
    # --------------------------------------------------

    return {
        "model": model,

        "metrics": {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "Training_Observations": int(len(train_data)),
            "Test_Observations": int(len(test_data)),
            "Stocks_Used": int(dataset["Ticker"].nunique()),
        },

        "rankings": rankings,

        "feature_importance": feature_importance,

        "predictions": prediction_report,

        "model_features": RANKING_FEATURES.copy(),

        "forecast_horizon": forecast_horizon,

        "training_end_date": str(
            train_data["Date"].max()
        ),

        "training_target_end_date": str(
            train_data[TARGET_END_DATE_COLUMN].max()
        ),

        "test_start_date": str(
            test_data["Date"].min()
        ),
    }
