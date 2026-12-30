
import numpy as np
import pandas as pd


TRADING_DAYS = 252


def calculate_portfolio_calculation_breakdown(
    asset_returns,
    weights,
    risk_free_rate=0.06,
    investment_amount=None
):
    """
    Calculate transparent portfolio statistics and
    intermediate calculations using historical daily returns.

    Returns:
        Portfolio statistics
        Individual stock contribution table
        Annualized covariance matrix
        Correlation matrix
        Risk contribution table
    """

    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be a pandas DataFrame.")

    if asset_returns.empty:
        raise ValueError("Historical return data is empty.")

    if not isinstance(weights, dict) or not weights:
        raise ValueError("Valid portfolio weights are required.")

    risk_free_rate = float(risk_free_rate)

    if not np.isfinite(risk_free_rate) or risk_free_rate < 0:
        raise ValueError("Risk-free rate must be a valid non-negative number.")

    df = asset_returns.copy()

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="any")

    symbols = [
        symbol for symbol in weights
        if symbol in df.columns
    ]

    if len(symbols) < 1:
        raise ValueError("No matching stocks were found in the return data.")

    df = df[symbols]

    if len(df) < 30:
        raise ValueError("At least 30 common daily returns are required.")

    weight_series = pd.Series(
        {
            symbol: float(weights[symbol])
            for symbol in symbols
        },
        dtype=float
    )

    if not np.isfinite(weight_series).all():
        raise ValueError("Portfolio weights contain invalid values.")

    if (weight_series < 0).any():
        raise ValueError("Negative portfolio weights are not supported.")

    total_weight = weight_series.sum()

    if total_weight <= 0:
        raise ValueError("Total portfolio weight must be greater than zero.")

    # Normalize weights to 100%.
    weight_series = weight_series / total_weight

    # --------------------------------------------------
    # 1. INDIVIDUAL STOCK ANNUALIZED RETURNS
    # --------------------------------------------------

    daily_mean_returns = df.mean()

    annualized_stock_returns = (
        daily_mean_returns * TRADING_DAYS
    )

    # --------------------------------------------------
    # 2. ANNUALIZED COVARIANCE MATRIX
    # --------------------------------------------------

    daily_covariance = df.cov()

    annualized_covariance = (
        daily_covariance * TRADING_DAYS
    )

    # --------------------------------------------------
    # 3. PORTFOLIO EXPECTED RETURN
    # --------------------------------------------------

    portfolio_return = float(
        np.dot(
            weight_series.values,
            annualized_stock_returns.values
        )
    )

    # --------------------------------------------------
    # 4. PORTFOLIO VOLATILITY
    # --------------------------------------------------

    covariance_array = annualized_covariance.values

    weights_array = weight_series.values

    portfolio_variance = float(
        weights_array.T
        @ covariance_array
        @ weights_array
    )

    portfolio_variance = max(portfolio_variance, 0.0)

    portfolio_volatility = float(
        np.sqrt(portfolio_variance)
    )

    # --------------------------------------------------
    # 5. SHARPE RATIO
    # --------------------------------------------------

    if portfolio_volatility > 0:

        sharpe_ratio = (
            portfolio_return - risk_free_rate
        ) / portfolio_volatility

    else:

        sharpe_ratio = np.nan

    # --------------------------------------------------
    # 6. INDIVIDUAL STOCK RETURN CONTRIBUTION
    # --------------------------------------------------

    return_contributions = (
        weight_series * annualized_stock_returns
    )

    # --------------------------------------------------
    # 7. RISK CONTRIBUTION
    # --------------------------------------------------

    marginal_risk = (
        covariance_array @ weights_array
    )

    component_variance = (
        weights_array * marginal_risk
    )

    if portfolio_variance > 0:

        risk_contribution_percent = (
            component_variance / portfolio_variance
        ) * 100

    else:

        risk_contribution_percent = np.zeros(
            len(symbols)
        )

    # --------------------------------------------------
    # 8. INDIVIDUAL STOCK VOLATILITY
    # --------------------------------------------------

    individual_volatility = (
        df.std(ddof=1) * np.sqrt(TRADING_DAYS)
    )

    # --------------------------------------------------
    # 9. CONCENTRATION
    # --------------------------------------------------

    concentration_index = float(
        np.sum(weights_array ** 2)
    )

    effective_number_of_assets = (
        1 / concentration_index
        if concentration_index > 0
        else 0
    )

    # --------------------------------------------------
    # 10. BUILD STOCK CALCULATION TABLE
    # --------------------------------------------------

    stock_table = pd.DataFrame({
        "Symbol": symbols,
        "Portfolio Weight (%)": (
            weight_series.values * 100
        ),
        "Annualized Stock Return (%)": (
            annualized_stock_returns.values * 100
        ),
        "Return Contribution (%)": (
            return_contributions.values * 100
        ),
        "Individual Volatility (%)": (
            individual_volatility.values * 100
        ),
        "Risk Contribution (%)": (
            risk_contribution_percent
        )
    })

    if investment_amount is not None:

        investment_amount = float(investment_amount)

        if not np.isfinite(investment_amount) or investment_amount < 0:
            raise ValueError("Investment amount must be non-negative.")

        stock_table["Investment Amount (₹)"] = (
            stock_table["Portfolio Weight (%)"] / 100
        ) * investment_amount

    # --------------------------------------------------
    # 11. CORRELATION MATRIX
    # --------------------------------------------------

    correlation_matrix = df.corr()

    # --------------------------------------------------
    # 12. RETURN FINAL RESULTS
    # --------------------------------------------------

    return {
        "observations": len(df),
        "symbols": symbols,
        "weights": weight_series.to_dict(),
        "daily_mean_returns": daily_mean_returns,
        "annualized_stock_returns": annualized_stock_returns,
        "daily_covariance": daily_covariance,
        "annualized_covariance": annualized_covariance,
        "correlation_matrix": correlation_matrix,
        "portfolio_return": portfolio_return,
        "portfolio_variance": portfolio_variance,
        "portfolio_volatility": portfolio_volatility,
        "risk_free_rate": risk_free_rate,
        "sharpe_ratio": sharpe_ratio,
        "concentration_index": concentration_index,
        "effective_number_of_assets": effective_number_of_assets,
        "stock_table": stock_table
    }
