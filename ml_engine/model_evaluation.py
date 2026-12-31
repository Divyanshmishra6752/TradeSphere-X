
"""
TradeSphere X - ML Model Evaluation and Validation Engine

Provides:
1. Chronological train/test splitting.
2. Regression model evaluation.
3. Baseline comparison.
4. Classification model evaluation.
5. Expanding-window walk-forward validation.
6. Overfitting diagnostics.

Important:
- Never randomly shuffle financial time-series observations.
- Fit preprocessing and models only on training data.
- Purge overlapping target observations where required.
- This module evaluates models; it does not guarantee future performance.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
)


def _validate_non_negative_integer(value, name):
    """Validate an integer parameter without accepting booleans."""

    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer.")


def _validate_date_data(data, date_column="Date"):
    """
    Validate and chronologically sort date information.

    Preserves timestamps so they remain available for validation
    predictions and duplicate detection.
    """

    dataset = data.copy()

    if date_column in dataset.columns:
        dataset[date_column] = pd.to_datetime(
            dataset[date_column],
            errors="coerce"
        )

        if dataset[date_column].isna().any():
            raise ValueError("Date column contains invalid dates.")

        if dataset[date_column].duplicated().any():
            raise ValueError("Duplicate timestamps are not supported.")

        dataset = dataset.sort_values(
            date_column
        ).reset_index(drop=True)

    elif isinstance(dataset.index, pd.DatetimeIndex):
        if dataset.index.has_duplicates:
            raise ValueError("Duplicate timestamps are not supported.")

        dataset = dataset.sort_index()

        dataset[date_column] = dataset.index

        dataset = dataset.reset_index(drop=True)

    else:
        raise ValueError(
            "Provide a Date column or DatetimeIndex."
        )

    return dataset


def chronological_train_test_split(
    data,
    test_size=0.20,
    date_column="Date",
    target_horizon=0,
):
    """
    Split observations chronologically.

    If target_horizon is positive, observations immediately before
    the test period are purged to reduce overlapping target leakage.

    Returns:
        train_data, test_data
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Data must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Data cannot be empty.")

    if (
        not isinstance(test_size, (int, float, np.number))
        or isinstance(test_size, (bool, np.bool_))
        or not np.isfinite(test_size)
        or not 0 < test_size < 0.5
    ):
        raise ValueError("test_size must be between 0 and 0.5.")

    _validate_non_negative_integer(
        target_horizon,
        "target_horizon"
    )

    dataset = _validate_date_data(
        data,
        date_column
    )

    total_rows = len(dataset)

    split_index = int(total_rows * (1 - test_size))

    train_end = split_index - target_horizon

    if train_end < 1 or split_index >= total_rows:
        raise ValueError(
            "Not enough observations for the requested split and purge."
        )

    train_data = dataset.iloc[:train_end].copy()
    test_data = dataset.iloc[split_index:].copy()

    if train_data.empty or test_data.empty:
        raise ValueError(
            "Training and testing sets cannot be empty."
        )

    return train_data, test_data


def evaluate_regression_model(
    actual,
    predicted,
    baseline_predicted=None,
):
    """
    Evaluate regression predictions.

    Returns:
        MAE, RMSE, R2, directional accuracy,
        observation count and optional baseline comparison.

    Note:
        Directional accuracy compares the signs of actual and
        predicted values. It is not meaningful for every target,
        particularly non-negative volatility targets.
    """

    actual = np.asarray(
        actual,
        dtype=float
    ).reshape(-1)

    predicted = np.asarray(
        predicted,
        dtype=float
    ).reshape(-1)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    if len(actual) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if (
        not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError(
            "Evaluation arrays contain invalid values."
        )

    mse = mean_squared_error(
        actual,
        predicted
    )

    results = {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
        "RMSE": float(
            np.sqrt(mse)
        ),
        "R2": float(
            r2_score(
                actual,
                predicted,
                force_finite=True
            )
        ),
        "Directional_Accuracy": float(
            np.mean(
                np.sign(actual) == np.sign(predicted)
            ) * 100
        ),
        "Observations": int(len(actual)),
    }

    if baseline_predicted is not None:

        baseline = np.asarray(
            baseline_predicted,
            dtype=float
        ).reshape(-1)

        if len(baseline) != len(actual):
            raise ValueError(
                "Baseline and actual values must have equal lengths."
            )

        if not np.isfinite(baseline).all():
            raise ValueError(
                "Baseline predictions contain invalid values."
            )

        baseline_mae = mean_absolute_error(
            actual,
            baseline
        )

        results["Baseline_MAE"] = float(
            baseline_mae
        )

        if baseline_mae > 0:
            results["MAE_Improvement_Percent"] = float(
                (
                    (baseline_mae - results["MAE"])
                    / baseline_mae
                ) * 100
            )
        else:
            # Percentage improvement is undefined when baseline MAE is zero.
            results["MAE_Improvement_Percent"] = None

    return results


def evaluate_classification_model(
    actual,
    predicted,
):
    """
    Evaluate classification predictions.
    """

    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted labels must have equal lengths."
        )

    if len(actual) == 0:
        raise ValueError(
            "Evaluation data cannot be empty."
        )

    if (
        pd.isna(actual).any()
        or pd.isna(predicted).any()
    ):
        raise ValueError(
            "Classification labels cannot contain missing values."
        )

    labels = np.unique(
        np.concatenate([actual, predicted])
    )

    return {
        "Accuracy": float(
            accuracy_score(actual, predicted) * 100
        ),
        "Precision_Macro": float(
            precision_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),
        "Recall_Macro": float(
            recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),
        "F1_Macro": float(
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),
        "Confusion_Matrix": confusion_matrix(
            actual,
            predicted,
            labels=labels
        ),
        "Class_Labels": labels.tolist(),
        "Observations": int(len(actual)),
    }


def walk_forward_validation(
    data,
    feature_columns,
    target_column,
    model,
    n_splits=5,
    min_train_size=0.50,
    target_horizon=0,
):
    """
    Expanding-window walk-forward regression validation.

    Each fold trains only on earlier observations and evaluates
    on a later, unseen block.

    The estimator is cloned for each fold.

    Returns:
        Fold metrics, combined predictions and summary metrics.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Data must be a pandas DataFrame."
        )

    if (
        not isinstance(feature_columns, (list, tuple))
        or not feature_columns
    ):
        raise ValueError(
            "Provide at least one feature column."
        )

    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError(
            "Feature columns must not contain duplicates."
        )

    if target_column in feature_columns:
        raise ValueError(
            "The target column cannot also be a feature."
        )

    if not hasattr(model, "fit") or not hasattr(model, "predict"):
        raise TypeError(
            "Model must implement fit() and predict()."
        )

    if (
        not isinstance(n_splits, (int, np.integer))
        or isinstance(n_splits, (bool, np.bool_))
        or n_splits < 2
    ):
        raise ValueError(
            "n_splits must be an integer of at least 2."
        )

    if (
        not isinstance(min_train_size, (int, float, np.number))
        or isinstance(min_train_size, (bool, np.bool_))
        or not np.isfinite(min_train_size)
        or not 0 < min_train_size < 1
    ):
        raise ValueError(
            "min_train_size must be between 0 and 1."
        )

    _validate_non_negative_integer(
        target_horizon,
        "target_horizon"
    )

    if data.empty:
        raise ValueError("Data cannot be empty.")

    required_columns = list(feature_columns) + [target_column]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    dataset = _validate_date_data(data)

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan
    )

    dataset = dataset.dropna(
        subset=required_columns
    ).reset_index(drop=True)

    if dataset.empty:
        raise ValueError(
            "No valid observations remain after cleaning."
        )

    try:
        X = dataset[list(feature_columns)].astype(float)
        y = dataset[target_column].astype(float)

    except (ValueError, TypeError) as error:
        raise ValueError(
            "Features and target must contain numeric values."
        ) from error

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Features contain invalid values."
        )

    if not np.isfinite(y.to_numpy()).all():
        raise ValueError(
            "Target contains invalid values."
        )

    total_rows = len(dataset)

    initial_train_size = int(
        total_rows * min_train_size
    )

    if initial_train_size <= target_horizon:
        raise ValueError(
            "Insufficient initial training observations."
        )

    remaining_rows = total_rows - initial_train_size

    if remaining_rows < n_splits:
        raise ValueError(
            "Not enough observations for the requested number of folds."
        )

    fold_size = remaining_rows // n_splits

    fold_metrics = []
    prediction_records = []

    for fold in range(n_splits):

        test_start = (
            initial_train_size + fold * fold_size
        )

        if fold == n_splits - 1:
            test_end = total_rows
        else:
            test_end = test_start + fold_size

        # Purge training observations whose target windows
        # could overlap the current test period.
        train_end = test_start - target_horizon

        if train_end <= 0:
            continue

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        X_test = X.iloc[test_start:test_end]
        y_test = y.iloc[test_start:test_end]

        if X_test.empty:
            continue

        fold_model = clone(model)

        fold_model.fit(
            X_train,
            y_train
        )

        predictions = np.asarray(
            fold_model.predict(X_test),
            dtype=float
        ).reshape(-1)

        if len(predictions) != len(y_test):
            raise ValueError(
                "Model returned an unexpected number of predictions."
            )

        if not np.isfinite(predictions).all():
            raise ValueError(
                "Model generated invalid predictions."
            )

        metrics = evaluate_regression_model(
            y_test,
            predictions
        )

        metrics["Fold"] = fold + 1
        metrics["Training_Observations"] = len(X_train)
        metrics["Testing_Observations"] = len(X_test)

        fold_metrics.append(metrics)

        dates = dataset["Date"].iloc[
            test_start:test_end
        ].tolist()

        for date, actual_value, predicted_value in zip(
            dates,
            y_test.to_numpy(),
            predictions
        ):
            prediction_records.append({
                "Date": date,
                "Actual": float(actual_value),
                "Predicted": float(predicted_value),
                "Fold": fold + 1,
            })

    if not fold_metrics:
        raise ValueError(
            "No valid walk-forward folds were generated."
        )

    fold_results = pd.DataFrame(
        fold_metrics
    )

    predictions_df = pd.DataFrame(
        prediction_records
    )

    overall_metrics = evaluate_regression_model(
        predictions_df["Actual"],
        predictions_df["Predicted"]
    )

    return {
        "fold_metrics": fold_results,
        "predictions": predictions_df,
        "overall_metrics": overall_metrics,
        "n_splits": len(fold_results),
        "total_observations": total_rows,
    }


def diagnose_overfitting(
    training_metric,
    testing_metric,
    metric_name="MAE",
):
    """
    Compare training and testing errors.

    Intended for error metrics such as MAE and RMSE,
    where lower values are better.
    """

    try:
        training_metric = float(training_metric)
        testing_metric = float(testing_metric)

    except (TypeError, ValueError) as error:
        raise ValueError(
            "Metrics must be numeric values."
        ) from error

    if (
        not np.isfinite(training_metric)
        or not np.isfinite(testing_metric)
    ):
        raise ValueError(
            "Metrics must be finite numbers."
        )

    if training_metric < 0 or testing_metric < 0:
        raise ValueError(
            "Metrics cannot be negative."
        )

    if training_metric == 0:
        gap_percentage = (
            0.0 if testing_metric == 0 else float("inf")
        )
    else:
        gap_percentage = (
            (testing_metric - training_metric)
            / training_metric
        ) * 100

    if gap_percentage > 50:
        status = "High Overfitting Risk"

    elif gap_percentage > 20:
        status = "Possible Overfitting"

    elif gap_percentage < -20:
        status = "Review Model and Data"

    else:
        status = "No Major Error Gap Detected"

    return {
        "Metric": metric_name,
        "Training_Error": float(training_metric),
        "Testing_Error": float(testing_metric),
        "Error_Gap_Percent": float(gap_percentage),
        "Status": status,
    }
