
import numpy as np
import pandas as pd


# ==================================================
# 1. GENERAL SETTINGS AND VALIDATION
# ==================================================

TRADING_DAYS = 252


def validate_returns(returns):

    if returns is None:
        raise ValueError("Returns data is missing.")

    series = pd.Series(returns).copy()

    series = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if len(series) < 2:
        raise ValueError(
            "At least two valid return observations are required."
        )

    if not np.isfinite(series).all():
        raise ValueError(
            "Returns contain invalid numerical values."
        )

    if (series <= -1).any():
        raise ValueError(
            "Returns cannot be less than or equal to -100%."
        )

    return series.astype(float)


def validate_prices(prices):

    if prices is None or len(prices) == 0:
        raise ValueError("Price data is missing.")

    series = pd.Series(prices).copy()

    series = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if len(series) < 2:
        raise ValueError(
            "At least two valid prices are required."
        )

    if (series <= 0).any():
        raise ValueError(
            "Prices must be greater than zero."
        )

    return series.astype(float)


def validate_price_dataframe(price_data):

    if (
        price_data is None
        or not isinstance(price_data, pd.DataFrame)
        or price_data.empty
    ):
        raise ValueError(
            "A valid multi-stock price DataFrame is required."
        )

    df = price_data.copy()

    if df.columns.duplicated().any():
        raise ValueError(
            "Duplicate stock symbols are not allowed."
        )

    if len(df.columns) < 2:
        raise ValueError(
            "At least two stocks are required for portfolio analysis."
        )

    if df.columns.isna().any():
        raise ValueError(
            "Stock symbols cannot be missing."
        )

    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    df = df.sort_index()

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Do not forward-fill missing prices because that can
    # artificially reduce volatility and correlation.
    df = df.dropna(how="any")

    if len(df) < 3:
        raise ValueError(
            "Insufficient overlapping price observations."
        )

    if (df <= 0).any().any():
        raise ValueError(
            "All stock prices must be positive."
        )

    return df


# ==================================================
# 2. HISTORICAL RETURNS
# ==================================================

def calculate_returns(prices):

    prices = validate_prices(prices)

    returns = prices.pct_change().dropna()

    if returns.empty:
        raise ValueError(
            "Unable to calculate historical returns."
        )

    return returns


def calculate_asset_returns(price_data):

    df = validate_price_dataframe(price_data)

    returns = df.pct_change(
        fill_method=None
    )

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna(how="any")

    if len(returns) < 2:
        raise ValueError(
            "Insufficient return observations."
        )

    return returns


# ==================================================
# 3. PORTFOLIO WEIGHT CALCULATION
# ==================================================

def calculate_portfolio_weights(
    market_values=None,
    custom_weights=None
):

    if custom_weights is not None:

        weights = pd.Series(
            custom_weights,
            dtype=float
        )

        if weights.empty:
            raise ValueError(
                "Custom weights cannot be empty."
            )

        if weights.isna().any():
            raise ValueError(
                "Custom weights contain missing values."
            )

        if not np.isfinite(weights).all():
            raise ValueError(
                "Custom weights contain invalid values."
            )

        if (weights < 0).any():
            raise ValueError(
                "Negative weights are not supported in this long-only engine."
            )

        total = float(weights.sum())

        if total <= 0:
            raise ValueError(
                "Total custom portfolio weight must be positive."
            )

        # Accept weights entered as fractions or percentages.
        # Normalize to 100% to remove rounding differences.
        weights = weights / total

        weights.name = "Weight"

        return weights

    if market_values is None:
        raise ValueError(
            "Provide market values or custom weights."
        )

    values = pd.Series(
        market_values,
        dtype=float
    )

    if values.empty:
        raise ValueError(
            "Market values cannot be empty."
        )

    if values.isna().any():
        raise ValueError(
            "Market values contain missing values."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Market values contain invalid values."
        )

    if (values < 0).any():
        raise ValueError(
            "Negative market values are not supported."
        )

    total_value = float(values.sum())

    if total_value <= 0:
        raise ValueError(
            "Total portfolio market value must be positive."
        )

    weights = values / total_value

    weights.name = "Weight"

    return weights


# ==================================================
# 4. PORTFOLIO RETURNS
# ==================================================

def calculate_portfolio_returns(
    asset_returns,
    weights
):

    if (
        asset_returns is None
        or not isinstance(asset_returns, pd.DataFrame)
        or asset_returns.empty
    ):
        raise ValueError(
            "Asset returns DataFrame is required."
        )

    if not isinstance(weights, pd.Series):
        weights = pd.Series(weights, dtype=float)

    missing_assets = [
        symbol for symbol in weights.index
        if symbol not in asset_returns.columns
    ]

    if missing_assets:
        raise ValueError(
            "Missing returns for: "
            + ", ".join(map(str, missing_assets))
        )

    aligned_returns = asset_returns[
        weights.index
    ].copy()

    aligned_returns = aligned_returns.dropna(
        how="any"
    )

    if len(aligned_returns) < 2:
        raise ValueError(
            "Insufficient overlapping asset returns."
        )

    portfolio_returns = (
        aligned_returns @ weights
    )

    portfolio_returns.name = "Portfolio Return"

    return portfolio_returns


# ==================================================
# 5. PORTFOLIO VOLATILITY
# ==================================================

def calculate_volatility(
    returns,
    periods=TRADING_DAYS
):

    returns = validate_returns(returns)

    if periods <= 0:
        raise ValueError(
            "Annualization periods must be positive."
        )

    daily_volatility = returns.std(ddof=1)

    annualized_volatility = (
        daily_volatility * np.sqrt(periods)
    )

    return {

        "daily_volatility": float(daily_volatility),

        "annualized_volatility": float(
            annualized_volatility
        ),

        "annualized_volatility_pct": float(
            annualized_volatility * 100
        )

    }


# ==================================================
# 6. SHARPE RATIO
# ==================================================

def calculate_sharpe_ratio(
    returns,
    risk_free_rate=0.06,
    periods=TRADING_DAYS
):

    returns = validate_returns(returns)

    if periods <= 0:
        raise ValueError(
            "Annualization periods must be positive."
        )

    if risk_free_rate <= -1:
        raise ValueError(
            "Risk-free rate must be greater than -100%."
        )

    daily_risk_free_rate = (
        (1 + risk_free_rate)
        ** (1 / periods)
    ) - 1

    excess_returns = (
        returns - daily_risk_free_rate
    )

    volatility = excess_returns.std(ddof=1)

    if volatility == 0 or pd.isna(volatility):
        return 0.0

    sharpe = (
        excess_returns.mean()
        / volatility
    ) * np.sqrt(periods)

    return float(sharpe)


# ==================================================
# 7. DOWNSIDE DEVIATION
# ==================================================

def calculate_downside_deviation(
    returns,
    minimum_acceptable_return=0.0,
    periods=TRADING_DAYS
):

    returns = validate_returns(returns)

    if periods <= 0:
        raise ValueError(
            "Annualization periods must be positive."
        )

    if not np.isfinite(minimum_acceptable_return):
        raise ValueError(
            "Minimum acceptable return must be finite."
        )

    downside_returns = np.minimum(
        returns - minimum_acceptable_return,
        0
    )

    downside_deviation = np.sqrt(
        np.mean(downside_returns ** 2)
    )

    annualized_downside_deviation = (
        downside_deviation * np.sqrt(periods)
    )

    return {

        "daily_downside_deviation": float(
            downside_deviation
        ),

        "annualized_downside_deviation": float(
            annualized_downside_deviation
        ),

        "annualized_downside_deviation_pct": float(
            annualized_downside_deviation * 100
        )

    }


# ==================================================
# 8. SORTINO RATIO
# ==================================================

def calculate_sortino_ratio(
    returns,
    risk_free_rate=0.06,
    periods=TRADING_DAYS
):

    returns = validate_returns(returns)

    if periods <= 0:
        raise ValueError(
            "Annualization periods must be positive."
        )

    if risk_free_rate <= -1:
        raise ValueError(
            "Risk-free rate must be greater than -100%."
        )

    daily_target = (
        (1 + risk_free_rate) ** (1 / periods)
    ) - 1

    excess_returns = returns - daily_target

    downside = np.minimum(
        excess_returns,
        0
    )

    downside_deviation = np.sqrt(
        np.mean(downside ** 2)
    )

    if downside_deviation == 0:
        return 0.0

    sortino = (
        excess_returns.mean()
        / downside_deviation
    ) * np.sqrt(periods)

    return float(sortino)


# ==================================================
# 9. MAXIMUM DRAWDOWN
# ==================================================

def calculate_drawdown(returns):

    returns = validate_returns(returns)

    # Include initial capital as the initial peak.
    equity_curve = (
        1 + returns
    ).cumprod()

    running_peak = np.maximum.accumulate(
        np.concatenate([
            [1.0],
            equity_curve.to_numpy()
        ])
    )[1:]

    drawdown = (
        equity_curve.to_numpy()
        / running_peak
    ) - 1

    drawdown = pd.Series(
        drawdown,
        index=equity_curve.index,
        name="Drawdown"
    )

    maximum_drawdown = float(
        drawdown.min()
    )

    return {

        "equity_curve": equity_curve,

        "drawdown": drawdown,

        "maximum_drawdown": maximum_drawdown,

        "maximum_drawdown_pct": (
            maximum_drawdown * 100
        )

    }


# ==================================================
# 10. HISTORICAL VALUE AT RISK
# ==================================================

def calculate_historical_var(
    returns,
    confidence_level=0.95,
    portfolio_value=1.0
):

    returns = validate_returns(returns)

    if not 0 < confidence_level < 1:
        raise ValueError(
            "Confidence level must be between 0 and 1."
        )

    if portfolio_value <= 0:
        raise ValueError(
            "Portfolio value must be positive."
        )

    return_threshold = float(
        returns.quantile(1 - confidence_level)
    )

    var_amount = max(
        0,
        -return_threshold * portfolio_value
    )

    return {

        "confidence_level": confidence_level,

        "return_threshold": return_threshold,

        "var_amount": float(var_amount),

        "var_pct": float(
            var_amount / portfolio_value * 100
        )

    }


# ==================================================
# 11. CONDITIONAL VALUE AT RISK
# ==================================================

def calculate_historical_cvar(
    returns,
    confidence_level=0.95,
    portfolio_value=1.0
):

    returns = validate_returns(returns)

    if not 0 < confidence_level < 1:
        raise ValueError(
            "Confidence level must be between 0 and 1."
        )

    if portfolio_value <= 0:
        raise ValueError(
            "Portfolio value must be positive."
        )

    threshold = returns.quantile(
        1 - confidence_level
    )

    tail_returns = returns[
        returns <= threshold
    ]

    if tail_returns.empty:
        return 0.0

    average_tail_return = float(
        tail_returns.mean()
    )

    cvar_amount = max(
        0,
        -average_tail_return * portfolio_value
    )

    return float(cvar_amount)


# ==================================================
# 12. BETA AND JENSEN'S ALPHA
# ==================================================

def calculate_beta_alpha(
    asset_returns,
    benchmark_returns,
    risk_free_rate=0.06,
    periods=TRADING_DAYS
):

    asset = pd.Series(
        asset_returns
    )

    benchmark = pd.Series(
        benchmark_returns
    )

    asset = pd.to_numeric(
        asset,
        errors="coerce"
    )

    benchmark = pd.to_numeric(
        benchmark,
        errors="coerce"
    )

    aligned = pd.concat(
        [asset, benchmark],
        axis=1,
        join="inner"
    ).dropna()

    aligned.columns = [
        "asset",
        "benchmark"
    ]

    if len(aligned) < 2:
        raise ValueError(
            "Insufficient overlapping return observations."
        )

    asset = aligned["asset"]
    benchmark = aligned["benchmark"]

    benchmark_variance = benchmark.var(
        ddof=1
    )

    if (
        benchmark_variance == 0
        or pd.isna(benchmark_variance)
    ):
        raise ValueError(
            "Benchmark variance is zero."
        )

    if risk_free_rate <= -1 or periods <= 0:
        raise ValueError(
            "Invalid risk-free rate or annualization periods."
        )

    beta = (
        asset.cov(benchmark)
        / benchmark_variance
    )

    annual_asset_return = (
        (1 + asset.mean()) ** periods
    ) - 1

    annual_benchmark_return = (
        (1 + benchmark.mean()) ** periods
    ) - 1

    alpha = (
        annual_asset_return
        - risk_free_rate
        - beta * (
            annual_benchmark_return
            - risk_free_rate
        )
    )

    return {

        "beta": float(beta),

        "alpha": float(alpha),

        "alpha_pct": float(alpha * 100),

        "annual_asset_return": float(
            annual_asset_return
        ),

        "annual_benchmark_return": float(
            annual_benchmark_return
        )

    }


# ==================================================
# 13. CORRELATION MATRIX
# ==================================================

def calculate_correlation_matrix(price_data):

    if (
        price_data is None
        or not isinstance(price_data, pd.DataFrame)
        or price_data.empty
    ):
        raise ValueError(
            "Price DataFrame is empty or invalid."
        )

    clean_prices = price_data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    returns = clean_prices.pct_change(
        fill_method=None
    )

    correlation = returns.corr(
        min_periods=2
    )

    return correlation


# ==================================================
# 14. COVARIANCE MATRIX
# ==================================================

def calculate_covariance_matrix(
    asset_returns,
    periods=TRADING_DAYS
):

    if (
        asset_returns is None
        or not isinstance(asset_returns, pd.DataFrame)
        or asset_returns.empty
    ):
        raise ValueError(
            "Asset returns DataFrame is required."
        )

    if periods <= 0:
        raise ValueError(
            "Annualization periods must be positive."
        )

    returns = asset_returns.dropna(
        how="any"
    )

    if len(returns) < 2:
        raise ValueError(
            "Insufficient observations for covariance."
        )

    return returns.cov() * periods


# ==================================================
# 15. PORTFOLIO RISK CONTRIBUTION
# ==================================================

def calculate_risk_contributions(
    asset_returns,
    weights,
    periods=TRADING_DAYS
):

    if not isinstance(weights, pd.Series):
        weights = pd.Series(weights, dtype=float)

    returns = asset_returns[
        weights.index
    ].dropna(how="any")

    if len(returns) < 2:
        raise ValueError(
            "Insufficient observations for risk contributions."
        )

    covariance = returns.cov() * periods

    weight_array = weights.to_numpy(
        dtype=float
    )

    covariance_array = covariance.to_numpy(
        dtype=float
    )

    portfolio_variance = float(
        weight_array
        @ covariance_array
        @ weight_array
    )

    portfolio_variance = max(
        portfolio_variance,
        0
    )

    portfolio_volatility = np.sqrt(
        portfolio_variance
    )

    if portfolio_volatility <= 0:
        raise ValueError(
            "Portfolio volatility is zero."
        )

    covariance_times_weights = (
        covariance_array @ weight_array
    )

    marginal_contributions = (
        covariance_times_weights
        / portfolio_volatility
    )

    component_contributions = (
        weight_array
        * marginal_contributions
    )

    percentage_contributions = (
        component_contributions
        / portfolio_volatility
    ) * 100

    result = pd.DataFrame({

        "Weight (%)": weight_array * 100,

        "Marginal Risk Contribution (%)":
            marginal_contributions * 100,

        "Component Risk Contribution (%)":
            component_contributions * 100,

        "Risk Contribution (%)":
            percentage_contributions

    }, index=weights.index)

    result.index.name = "Stock"

    return {

        "portfolio_volatility": float(
            portfolio_volatility
        ),

        "contributions": result,

        "total_component_contribution": float(
            component_contributions.sum()
        ),

        "covariance_matrix": covariance

    }


# ==================================================
# 16. DIVERSIFICATION RATIO
# ==================================================

def calculate_diversification_ratio(
    asset_returns,
    weights,
    periods=TRADING_DAYS
):

    returns = asset_returns[
        weights.index
    ].dropna(how="any")

    if len(returns) < 2:
        raise ValueError(
            "Insufficient observations for diversification analysis."
        )

    individual_volatility = (
        returns.std(ddof=1) * np.sqrt(periods)
    )

    weighted_average_volatility = float(
        (individual_volatility * weights).sum()
    )

    portfolio_returns = (
        returns @ weights
    )

    portfolio_volatility = float(
        portfolio_returns.std(ddof=1)
        * np.sqrt(periods)
    )

    if portfolio_volatility <= 0:
        return 0.0

    return float(
        weighted_average_volatility
        / portfolio_volatility
    )


# ==================================================
# 17. COMPLETE MULTI-ASSET PORTFOLIO ANALYSIS
# ==================================================

def calculate_portfolio_risk_report(
    price_data,
    market_values=None,
    custom_weights=None,
    benchmark_prices=None,
    risk_free_rate=0.06,
    confidence_level=0.95,
    portfolio_value=None
):

    # ----------------------------------------------
    # VALIDATE DATA
    # ----------------------------------------------

    prices = validate_price_dataframe(
        price_data
    )

    asset_returns = calculate_asset_returns(
        prices
    )

    # ----------------------------------------------
    # CALCULATE WEIGHTS
    # ----------------------------------------------

    weights = calculate_portfolio_weights(
        market_values=market_values,
        custom_weights=custom_weights
    )

    missing_assets = [
        symbol for symbol in weights.index
        if symbol not in asset_returns.columns
    ]

    if missing_assets:
        raise ValueError(
            "Missing price data for: "
            + ", ".join(map(str, missing_assets))
        )

    asset_returns = asset_returns[
        weights.index
    ].dropna(how="any")

    if len(asset_returns) < 2:
        raise ValueError(
            "Insufficient aligned asset returns."
        )

    # ----------------------------------------------
    # PORTFOLIO RETURNS
    # ----------------------------------------------

    portfolio_returns = calculate_portfolio_returns(
        asset_returns,
        weights
    )

    # ----------------------------------------------
    # PORTFOLIO VALUE
    # ----------------------------------------------

    if portfolio_value is None:

        if market_values is not None:

            portfolio_value = float(
                pd.Series(
                    market_values,
                    dtype=float
                ).sum()
            )

        else:

            portfolio_value = 100000.0

    if (
        not np.isfinite(portfolio_value)
        or portfolio_value <= 0
    ):
        raise ValueError(
            "Portfolio value must be positive."
        )

    # ----------------------------------------------
    # CORE RISK METRICS
    # ----------------------------------------------

    volatility = calculate_volatility(
        portfolio_returns
    )

    sharpe = calculate_sharpe_ratio(
        portfolio_returns,
        risk_free_rate=risk_free_rate
    )

    downside = calculate_downside_deviation(
        portfolio_returns
    )

    sortino = calculate_sortino_ratio(
        portfolio_returns,
        risk_free_rate=risk_free_rate
    )

    drawdown = calculate_drawdown(
        portfolio_returns
    )

    var_result = calculate_historical_var(
        portfolio_returns,
        confidence_level=confidence_level,
        portfolio_value=portfolio_value
    )

    cvar_result = calculate_historical_cvar(
        portfolio_returns,
        confidence_level=confidence_level,
        portfolio_value=portfolio_value
    )

    # ----------------------------------------------
    # CORRELATION AND COVARIANCE
    # ----------------------------------------------

    correlation = asset_returns.corr()

    covariance = calculate_covariance_matrix(
        asset_returns
    )

    # ----------------------------------------------
    # RISK CONTRIBUTIONS
    # ----------------------------------------------

    risk_contribution = calculate_risk_contributions(
        asset_returns,
        weights
    )

    diversification_ratio = calculate_diversification_ratio(
        asset_returns,
        weights
    )

    # ----------------------------------------------
    # ASSET-WISE PERFORMANCE
    # ----------------------------------------------

    asset_annual_returns = (
        (1 + asset_returns.mean()) ** TRADING_DAYS
    ) - 1

    asset_annual_volatility = (
        asset_returns.std(ddof=1)
        * np.sqrt(TRADING_DAYS)
    )

    asset_analysis = pd.DataFrame({

        "Weight (%)": weights * 100,

        "Annual Return (%)":
            asset_annual_returns * 100,

        "Annual Volatility (%)":
            asset_annual_volatility * 100

    })

    # ----------------------------------------------
    # BETA AND ALPHA
    # ----------------------------------------------

    beta_alpha = None

    if benchmark_prices is not None:

        benchmark_returns = calculate_returns(
            benchmark_prices
        )

        beta_alpha = calculate_beta_alpha(
            portfolio_returns,
            benchmark_returns,
            risk_free_rate=risk_free_rate
        )

    # ----------------------------------------------
    # PORTFOLIO EQUITY CURVE
    # ----------------------------------------------

    equity_curve = (
        portfolio_value
        * (1 + portfolio_returns).cumprod()
    )

    # ----------------------------------------------
    # RESULT
    # ----------------------------------------------

    return {

        "observations": int(
            len(portfolio_returns)
        ),

        "portfolio_value": float(
            portfolio_value
        ),

        "weights": weights,

        "portfolio_returns": portfolio_returns,

        "equity_curve": equity_curve,

        "volatility": volatility,

        "sharpe_ratio": sharpe,

        "downside_deviation": downside,

        "sortino_ratio": sortino,

        "drawdown": drawdown,

        "var": var_result,

        "cvar": cvar_result,

        "correlation_matrix": correlation,

        "covariance_matrix": covariance,

        "risk_contributions": risk_contribution,

        "diversification_ratio": diversification_ratio,

        "asset_analysis": asset_analysis,

        "beta_alpha": beta_alpha

    }


# ==================================================
# 18. SINGLE-ASSET RISK REPORT
# ==================================================

def calculate_risk_report(
    prices,
    benchmark_prices=None,
    risk_free_rate=0.06,
    confidence_level=0.95,
    portfolio_value=100000
):

    prices = validate_prices(prices)

    returns = calculate_returns(prices)

    volatility = calculate_volatility(
        returns
    )

    sharpe = calculate_sharpe_ratio(
        returns,
        risk_free_rate=risk_free_rate
    )

    downside = calculate_downside_deviation(
        returns
    )

    sortino = calculate_sortino_ratio(
        returns,
        risk_free_rate=risk_free_rate
    )

    drawdown = calculate_drawdown(
        returns
    )

    var_result = calculate_historical_var(
        returns,
        confidence_level=confidence_level,
        portfolio_value=portfolio_value
    )

    cvar_result = calculate_historical_cvar(
        returns,
        confidence_level=confidence_level,
        portfolio_value=portfolio_value
    )

    beta_alpha = None

    if benchmark_prices is not None:

        benchmark_returns = calculate_returns(
            benchmark_prices
        )

        beta_alpha = calculate_beta_alpha(
            returns,
            benchmark_returns,
            risk_free_rate=risk_free_rate
        )

    return {

        "observations": int(len(returns)),

        "volatility": volatility,

        "sharpe_ratio": sharpe,

        "downside_deviation": downside,

        "sortino_ratio": sortino,

        "drawdown": drawdown,

        "var": var_result,

        "cvar": cvar_result,

        "beta_alpha": beta_alpha,

        "returns": returns

    }
