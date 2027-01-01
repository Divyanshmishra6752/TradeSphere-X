import numpy as np
import pandas as pd
import pytest

from core.risk_engine import (
    validate_returns,
    validate_prices,
    validate_price_dataframe,
    calculate_returns,
    calculate_asset_returns,
    calculate_portfolio_weights,
    calculate_portfolio_returns,
    calculate_volatility,
    calculate_sharpe_ratio,
    calculate_downside_deviation,
    calculate_sortino_ratio,
    calculate_drawdown,
    calculate_historical_var,
    calculate_historical_cvar,
    calculate_beta_alpha,
    calculate_correlation_matrix,
    calculate_covariance_matrix,
    calculate_risk_contributions,
    calculate_diversification_ratio,
    calculate_portfolio_risk_report,
    calculate_risk_report,
)


# ==================================================
# FIXTURES
# ==================================================

@pytest.fixture
def sample_returns():
    return pd.Series(
        [0.01, -0.02, 0.015, -0.01, 0.025, 0.005, -0.015, 0.02]
    )


@pytest.fixture
def sample_prices():
    return pd.Series(
        [100, 102, 101, 105, 103, 108, 110, 107, 112, 115]
    )


@pytest.fixture
def sample_price_data():
    dates = pd.date_range("2026-01-01", periods=12, freq="B")

    return pd.DataFrame(
        {
            "RELIANCE": [
                100, 102, 101, 104, 106, 105,
                108, 110, 109, 113, 115, 118
            ],
            "TCS": [
                200, 201, 203, 202, 205, 207,
                206, 209, 211, 210, 214, 216
            ],
            "INFY": [
                150, 149, 152, 154, 153, 156,
                158, 157, 160, 162, 161, 165
            ],
        },
        index=dates,
    )


@pytest.fixture
def sample_asset_returns(sample_price_data):
    return calculate_asset_returns(sample_price_data)


@pytest.fixture
def sample_weights():
    return pd.Series(
        {
            "RELIANCE": 0.4,
            "TCS": 0.35,
            "INFY": 0.25,
        }
    )


# ==================================================
# 1. RETURN VALIDATION
# ==================================================

def test_validate_returns_returns_numeric_series(sample_returns):
    result = validate_returns(sample_returns)

    assert isinstance(result, pd.Series)
    assert len(result) == len(sample_returns)
    assert result.dtype == float


def test_validate_returns_rejects_missing_data():
    with pytest.raises(ValueError, match="missing"):
        validate_returns(None)


def test_validate_returns_rejects_insufficient_observations():
    with pytest.raises(ValueError, match="At least two"):
        validate_returns([0.01])


def test_validate_returns_removes_invalid_strings():
    result = validate_returns([0.01, "invalid", 0.02])

    assert len(result) == 2


def test_validate_returns_rejects_infinite_values():
    with pytest.raises(ValueError, match="invalid numerical"):
        validate_returns([0.01, np.inf, 0.02])


@pytest.mark.parametrize("value", [-1, -1.5])
def test_validate_returns_rejects_loss_of_100_percent_or_more(value):
    with pytest.raises(ValueError, match="less than or equal to -100%"):
        validate_returns([0.01, value])


# ==================================================
# 2. PRICE VALIDATION
# ==================================================

def test_validate_prices_returns_numeric_series(sample_prices):
    result = validate_prices(sample_prices)

    assert isinstance(result, pd.Series)
    assert len(result) == len(sample_prices)


def test_validate_prices_rejects_missing_data():
    with pytest.raises(ValueError, match="missing"):
        validate_prices(None)


def test_validate_prices_rejects_empty_data():
    with pytest.raises(ValueError, match="missing"):
        validate_prices([])


def test_validate_prices_rejects_insufficient_observations():
    with pytest.raises(ValueError, match="At least two"):
        validate_prices([100])


@pytest.mark.parametrize("price", [0, -10])
def test_validate_prices_rejects_non_positive_prices(price):
    with pytest.raises(ValueError, match="greater than zero"):
        validate_prices([100, price, 110])


# ==================================================
# 3. PRICE DATAFRAME VALIDATION
# ==================================================

def test_validate_price_dataframe_accepts_valid_data(sample_price_data):
    result = validate_price_dataframe(sample_price_data)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == sample_price_data.shape


def test_validate_price_dataframe_rejects_none():
    with pytest.raises(ValueError, match="valid multi-stock"):
        validate_price_dataframe(None)


def test_validate_price_dataframe_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="valid multi-stock"):
        validate_price_dataframe(pd.DataFrame())


def test_validate_price_dataframe_requires_two_stocks():
    data = pd.DataFrame(
        {"RELIANCE": [100, 101, 102]}
    )

    with pytest.raises(ValueError, match="At least two stocks"):
        validate_price_dataframe(data)


def test_validate_price_dataframe_drops_missing_rows():
    data = pd.DataFrame(
        {
            "A": [100, 101, np.nan, 103, 104],
            "B": [200, 201, 202, 203, 204],
        }
    )

    result = validate_price_dataframe(data)

    assert len(result) == 4
    assert result.isna().sum().sum() == 0


def test_validate_price_dataframe_rejects_non_positive_prices():
    data = pd.DataFrame(
        {
            "A": [100, 101, 102, 103],
            "B": [200, 201, 0, 203],
        }
    )

    with pytest.raises(ValueError, match="positive"):
        validate_price_dataframe(data)


def test_validate_price_dataframe_sorts_dates(sample_price_data):
    reversed_data = sample_price_data.iloc[::-1]

    result = validate_price_dataframe(reversed_data)

    assert result.index.is_monotonic_increasing


# ==================================================
# 4. HISTORICAL RETURNS
# ==================================================

def test_calculate_returns_matches_percentage_change(sample_prices):
    result = calculate_returns(sample_prices)

    expected = sample_prices.pct_change().dropna()

    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_calculate_returns_rejects_invalid_prices():
    with pytest.raises(ValueError):
        calculate_returns([100])


def test_calculate_asset_returns_returns_dataframe(sample_price_data):
    result = calculate_asset_returns(sample_price_data)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == list(sample_price_data.columns)
    assert len(result) == len(sample_price_data) - 1


def test_calculate_asset_returns_rejects_single_asset():
    data = pd.DataFrame({"A": [100, 101, 102, 103]})

    with pytest.raises(ValueError, match="At least two stocks"):
        calculate_asset_returns(data)


# ==================================================
# 5. PORTFOLIO WEIGHTS
# ==================================================

def test_weights_from_market_values():
    result = calculate_portfolio_weights(
        market_values={
            "A": 600,
            "B": 400,
        }
    )

    assert result["A"] == pytest.approx(0.6)
    assert result["B"] == pytest.approx(0.4)
    assert result.sum() == pytest.approx(1.0)


def test_custom_weights_are_normalized():
    result = calculate_portfolio_weights(
        custom_weights={
            "A": 60,
            "B": 40,
        }
    )

    assert result.sum() == pytest.approx(1.0)
    assert result["A"] == pytest.approx(0.6)


def test_custom_weights_accept_fractional_inputs():
    result = calculate_portfolio_weights(
        custom_weights={
            "A": 0.3,
            "B": 0.7,
        }
    )

    assert result["A"] == pytest.approx(0.3)
    assert result["B"] == pytest.approx(0.7)


def test_weights_reject_missing_inputs():
    with pytest.raises(ValueError, match="Provide market values"):
        calculate_portfolio_weights()


def test_weights_reject_empty_custom_weights():
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_portfolio_weights(custom_weights={})


def test_weights_reject_negative_custom_weights():
    with pytest.raises(ValueError, match="Negative weights"):
        calculate_portfolio_weights(
            custom_weights={"A": 1, "B": -1}
        )


def test_weights_reject_zero_total_custom_weights():
    with pytest.raises(ValueError, match="must be positive"):
        calculate_portfolio_weights(
            custom_weights={"A": 0, "B": 0}
        )


def test_weights_reject_negative_market_values():
    with pytest.raises(ValueError, match="Negative market values"):
        calculate_portfolio_weights(
            market_values={"A": 100, "B": -50}
        )


def test_weights_reject_zero_total_market_value():
    with pytest.raises(ValueError, match="must be positive"):
        calculate_portfolio_weights(
            market_values={"A": 0, "B": 0}
        )


def test_weights_reject_missing_custom_values():
    with pytest.raises(ValueError, match="missing values"):
        calculate_portfolio_weights(
            custom_weights={"A": 0.5, "B": np.nan}
        )


# ==================================================
# 6. PORTFOLIO RETURNS
# ==================================================

def test_portfolio_returns_calculate_correctly():
    returns = pd.DataFrame(
        {
            "A": [0.10, 0.20, 0.05],
            "B": [0.00, 0.10, 0.15],
        }
    )

    weights = pd.Series({"A": 0.6, "B": 0.4})

    result = calculate_portfolio_returns(returns, weights)

    expected = returns @ weights

    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_portfolio_returns_reject_missing_asset():
    returns = pd.DataFrame({"A": [0.01, 0.02, 0.03]})
    weights = pd.Series({"A": 0.5, "B": 0.5})

    with pytest.raises(ValueError, match="Missing returns"):
        calculate_portfolio_returns(returns, weights)


def test_portfolio_returns_reject_empty_dataframe():
    with pytest.raises(ValueError, match="Asset returns DataFrame"):
        calculate_portfolio_returns(
            pd.DataFrame(),
            pd.Series({"A": 1.0}),
        )


# ==================================================
# 7. VOLATILITY
# ==================================================

def test_volatility_returns_expected_metrics(sample_returns):
    result = calculate_volatility(sample_returns, periods=252)

    expected_daily = sample_returns.std(ddof=1)

    assert result["daily_volatility"] == pytest.approx(expected_daily)
    assert result["annualized_volatility"] == pytest.approx(
        expected_daily * np.sqrt(252)
    )
    assert result["annualized_volatility_pct"] == pytest.approx(
        expected_daily * np.sqrt(252) * 100
    )


def test_volatility_rejects_non_positive_periods(sample_returns):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_volatility(sample_returns, periods=0)


# ==================================================
# 8. SHARPE RATIO
# ==================================================

def test_sharpe_ratio_returns_numeric_value(sample_returns):
    result = calculate_sharpe_ratio(
        sample_returns,
        risk_free_rate=0.06,
        periods=252,
    )

    assert isinstance(result, float)
    assert np.isfinite(result)


def test_sharpe_ratio_returns_zero_for_constant_returns():
    result = calculate_sharpe_ratio(
        [0.01, 0.01, 0.01, 0.01],
        risk_free_rate=0,
        periods=252,
    )

    assert result == 0.0


def test_sharpe_ratio_rejects_invalid_periods(sample_returns):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_sharpe_ratio(sample_returns, periods=0)


def test_sharpe_ratio_rejects_invalid_risk_free_rate(sample_returns):
    with pytest.raises(ValueError, match="greater than -100%"):
        calculate_sharpe_ratio(sample_returns, risk_free_rate=-1)


# ==================================================
# 9. DOWNSIDE DEVIATION
# ==================================================

def test_downside_deviation_returns_expected_metrics():
    returns = pd.Series([0.10, -0.10, 0.05, -0.05])

    result = calculate_downside_deviation(
        returns,
        minimum_acceptable_return=0,
        periods=252,
    )

    expected = np.sqrt(np.mean(np.array([0, -0.10, 0, -0.05]) ** 2))

    assert result["daily_downside_deviation"] == pytest.approx(expected)
    assert result["annualized_downside_deviation"] == pytest.approx(
        expected * np.sqrt(252)
    )


def test_downside_deviation_rejects_invalid_periods(sample_returns):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_downside_deviation(sample_returns, periods=0)


# ==================================================
# 10. SORTINO RATIO
# ==================================================

def test_sortino_ratio_returns_numeric_value(sample_returns):
    result = calculate_sortino_ratio(
        sample_returns,
        risk_free_rate=0.06,
        periods=252,
    )

    assert isinstance(result, float)
    assert np.isfinite(result)


def test_sortino_ratio_returns_zero_without_downside():
    result = calculate_sortino_ratio(
        [0.10, 0.12, 0.15, 0.20],
        risk_free_rate=0,
        periods=252,
    )

    assert result == 0.0


def test_sortino_ratio_rejects_invalid_periods(sample_returns):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_sortino_ratio(sample_returns, periods=0)


# ==================================================
# 11. DRAWDOWN
# ==================================================

def test_drawdown_returns_expected_structure(sample_returns):
    result = calculate_drawdown(sample_returns)

    assert "equity_curve" in result
    assert "drawdown" in result
    assert "maximum_drawdown" in result
    assert "maximum_drawdown_pct" in result


def test_drawdown_is_never_positive(sample_returns):
    result = calculate_drawdown(sample_returns)

    assert (result["drawdown"] <= 0).all()


def test_drawdown_is_zero_for_only_positive_returns():
    result = calculate_drawdown([0.10, 0.05, 0.08])

    assert result["maximum_drawdown"] == pytest.approx(0.0)


def test_drawdown_detects_loss_after_peak():
    result = calculate_drawdown([0.10, -0.20, 0.05])

    assert result["maximum_drawdown"] < 0
    assert result["maximum_drawdown_pct"] < 0


# ==================================================
# 12. HISTORICAL VAR
# ==================================================

def test_historical_var_returns_expected_structure(sample_returns):
    result = calculate_historical_var(
        sample_returns,
        confidence_level=0.95,
        portfolio_value=100000,
    )

    assert result["confidence_level"] == 0.95
    assert result["var_amount"] >= 0
    assert result["var_pct"] >= 0


def test_historical_var_scales_with_portfolio_value(sample_returns):
    small = calculate_historical_var(
        sample_returns,
        portfolio_value=10000,
    )

    large = calculate_historical_var(
        sample_returns,
        portfolio_value=20000,
    )

    assert large["var_amount"] == pytest.approx(
        small["var_amount"] * 2
    )


def test_historical_var_rejects_invalid_confidence(sample_returns):
    with pytest.raises(ValueError, match="between 0 and 1"):
        calculate_historical_var(
            sample_returns,
            confidence_level=1,
        )


def test_historical_var_rejects_non_positive_portfolio_value(
    sample_returns,
):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_historical_var(
            sample_returns,
            portfolio_value=0,
        )


# ==================================================
# 13. HISTORICAL CVAR
# ==================================================

def test_historical_cvar_returns_non_negative_value(sample_returns):
    result = calculate_historical_cvar(
        sample_returns,
        confidence_level=0.75,
        portfolio_value=100000,
    )

    assert isinstance(result, float)
    assert result >= 0


def test_historical_cvar_scales_with_portfolio_value(sample_returns):
    small = calculate_historical_cvar(
        sample_returns,
        confidence_level=0.75,
        portfolio_value=10000,
    )

    large = calculate_historical_cvar(
        sample_returns,
        confidence_level=0.75,
        portfolio_value=20000,
    )

    assert large == pytest.approx(small * 2)


def test_historical_cvar_rejects_invalid_confidence(sample_returns):
    with pytest.raises(ValueError, match="between 0 and 1"):
        calculate_historical_cvar(
            sample_returns,
            confidence_level=0,
        )


def test_historical_cvar_rejects_non_positive_portfolio_value(
    sample_returns,
):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_historical_cvar(
            sample_returns,
            portfolio_value=0,
        )


# ==================================================
# 14. BETA AND ALPHA
# ==================================================

def test_beta_alpha_returns_expected_structure():
    benchmark = pd.Series(
        [0.01, 0.02, -0.01, 0.03, -0.02, 0.015]
    )

    asset = benchmark * 1.5

    result = calculate_beta_alpha(
        asset,
        benchmark,
        risk_free_rate=0.06,
        periods=252,
    )

    assert result["beta"] == pytest.approx(1.5)
    assert "alpha" in result
    assert "alpha_pct" in result


def test_beta_alpha_rejects_insufficient_overlap():
    with pytest.raises(ValueError, match="Insufficient overlapping"):
        calculate_beta_alpha(
            [0.01, np.nan],
            [0.02, 0.03],
        )


def test_beta_alpha_rejects_zero_benchmark_variance():
    with pytest.raises(ValueError, match="variance is zero"):
        calculate_beta_alpha(
            [0.01, 0.02, 0.03],
            [0.02, 0.02, 0.02],
        )


def test_beta_alpha_rejects_invalid_periods():
    with pytest.raises(ValueError, match="Invalid risk-free"):
        calculate_beta_alpha(
            [0.01, 0.02, 0.03],
            [0.02, 0.03, 0.01],
            periods=0,
        )


# ==================================================
# 15. CORRELATION MATRIX
# ==================================================

def test_correlation_matrix_returns_dataframe(sample_price_data):
    result = calculate_correlation_matrix(sample_price_data)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (3, 3)


def test_correlation_matrix_has_unit_diagonal(sample_price_data):
    result = calculate_correlation_matrix(sample_price_data)

    assert np.allclose(np.diag(result), 1.0)


def test_correlation_matrix_rejects_empty_data():
    with pytest.raises(ValueError, match="empty or invalid"):
        calculate_correlation_matrix(pd.DataFrame())


# ==================================================
# 16. COVARIANCE MATRIX
# ==================================================

def test_covariance_matrix_returns_dataframe(sample_asset_returns):
    result = calculate_covariance_matrix(
        sample_asset_returns,
        periods=252,
    )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (3, 3)


def test_covariance_matrix_is_symmetric(sample_asset_returns):
    result = calculate_covariance_matrix(sample_asset_returns)

    assert np.allclose(result, result.T)


def test_covariance_matrix_rejects_invalid_periods(
    sample_asset_returns,
):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_covariance_matrix(
            sample_asset_returns,
            periods=0,
        )


def test_covariance_matrix_rejects_empty_data():
    with pytest.raises(ValueError, match="required"):
        calculate_covariance_matrix(pd.DataFrame())


# ==================================================
# 17. RISK CONTRIBUTIONS
# ==================================================

def test_risk_contributions_returns_expected_structure(
    sample_asset_returns,
    sample_weights,
):
    result = calculate_risk_contributions(
        sample_asset_returns,
        sample_weights,
    )

    assert "portfolio_volatility" in result
    assert "contributions" in result
    assert "total_component_contribution" in result
    assert "covariance_matrix" in result


def test_risk_contributions_sum_to_portfolio_volatility(
    sample_asset_returns,
    sample_weights,
):
    result = calculate_risk_contributions(
        sample_asset_returns,
        sample_weights,
    )

    assert result["total_component_contribution"] == pytest.approx(
        result["portfolio_volatility"]
    )


def test_risk_contributions_sum_to_100_percent(
    sample_asset_returns,
    sample_weights,
):
    result = calculate_risk_contributions(
        sample_asset_returns,
        sample_weights,
    )

    total = result["contributions"]["Risk Contribution (%)"].sum()

    assert total == pytest.approx(100.0)


# ==================================================
# 18. DIVERSIFICATION RATIO
# ==================================================

def test_diversification_ratio_returns_positive_value(
    sample_asset_returns,
    sample_weights,
):
    result = calculate_diversification_ratio(
        sample_asset_returns,
        sample_weights,
    )

    assert isinstance(result, float)
    assert result > 0


def test_diversification_ratio_is_one_for_identical_assets():
    base = pd.Series(
        [0.01, -0.02, 0.03, -0.01, 0.02, 0.01]
    )

    returns = pd.DataFrame(
        {
            "A": base,
            "B": base,
        }
    )

    weights = pd.Series({"A": 0.5, "B": 0.5})

    result = calculate_diversification_ratio(
        returns,
        weights,
    )

    assert result == pytest.approx(1.0)


# ==================================================
# 19. COMPLETE PORTFOLIO RISK REPORT
# ==================================================

def test_portfolio_risk_report_returns_expected_structure(
    sample_price_data,
    sample_weights,
):
    result = calculate_portfolio_risk_report(
        sample_price_data,
        custom_weights=sample_weights,
        portfolio_value=100000,
    )

    expected_keys = [
        "observations",
        "portfolio_value",
        "weights",
        "portfolio_returns",
        "equity_curve",
        "volatility",
        "sharpe_ratio",
        "downside_deviation",
        "sortino_ratio",
        "drawdown",
        "var",
        "cvar",
        "correlation_matrix",
        "covariance_matrix",
        "risk_contributions",
        "diversification_ratio",
        "asset_analysis",
        "beta_alpha",
    ]

    for key in expected_keys:
        assert key in result


def test_portfolio_risk_report_normalizes_weights(
    sample_price_data,
):
    result = calculate_portfolio_risk_report(
        sample_price_data,
        custom_weights={
            "RELIANCE": 40,
            "TCS": 35,
            "INFY": 25,
        },
    )

    assert result["weights"].sum() == pytest.approx(1.0)


def test_portfolio_risk_report_calculates_market_value(
    sample_price_data,
):
    result = calculate_portfolio_risk_report(
        sample_price_data,
        market_values={
            "RELIANCE": 40000,
            "TCS": 35000,
            "INFY": 25000,
        },
    )

    assert result["portfolio_value"] == pytest.approx(100000)


def test_portfolio_risk_report_includes_benchmark(
    sample_price_data,
):
    benchmark = pd.Series(
        [100, 101, 102, 101, 104, 105, 106, 108, 107, 110, 112, 114],
        index=sample_price_data.index,
    )

    result = calculate_portfolio_risk_report(
        sample_price_data,
        custom_weights={
            "RELIANCE": 0.4,
            "TCS": 0.35,
            "INFY": 0.25,
        },
        benchmark_prices=benchmark,
    )

    assert result["beta_alpha"] is not None
    assert "beta" in result["beta_alpha"]


def test_portfolio_risk_report_rejects_invalid_portfolio_value(
    sample_price_data,
):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_portfolio_risk_report(
            sample_price_data,
            custom_weights={
                "RELIANCE": 0.4,
                "TCS": 0.35,
                "INFY": 0.25,
            },
            portfolio_value=0,
        )


# ==================================================
# 20. SINGLE-ASSET RISK REPORT
# ==================================================

def test_single_asset_risk_report_returns_expected_structure(
    sample_prices,
):
    result = calculate_risk_report(
        sample_prices,
        portfolio_value=100000,
    )

    expected_keys = [
        "observations",
        "volatility",
        "sharpe_ratio",
        "downside_deviation",
        "sortino_ratio",
        "drawdown",
        "var",
        "cvar",
        "beta_alpha",
        "returns",
    ]

    for key in expected_keys:
        assert key in result


def test_single_asset_risk_report_includes_benchmark(
    sample_prices,
):
    benchmark = pd.Series(
        [100, 101, 102, 103, 102, 105, 106, 108, 110, 112]
    )

    result = calculate_risk_report(
        sample_prices,
        benchmark_prices=benchmark,
    )

    assert result["beta_alpha"] is not None
    assert "beta" in result["beta_alpha"]


def test_single_asset_risk_report_rejects_invalid_prices():
    with pytest.raises(ValueError):
        calculate_risk_report([100])


def test_single_asset_risk_report_rejects_invalid_portfolio_value(
    sample_prices,
):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_risk_report(
            sample_prices,
            portfolio_value=0,
        )
