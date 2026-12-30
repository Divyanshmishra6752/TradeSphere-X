
import numpy as np
import pandas as pd

from scipy.optimize import minimize


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

TRADING_DAYS = 252


# ==========================================================
# 2. DATA VALIDATION
# ==========================================================

def validate_returns_data(asset_returns):

    if not isinstance(asset_returns, pd.DataFrame):
        raise TypeError("Asset returns must be a pandas DataFrame.")

    if asset_returns.empty:
        raise ValueError("Asset returns data is empty.")

    if asset_returns.shape[1] < 2:
        raise ValueError(
            "At least two assets are required for portfolio optimization."
        )

    returns = asset_returns.copy()

    returns.columns = [
        str(column).strip().upper()
        for column in returns.columns
    ]

    if returns.columns.duplicated().any():
        raise ValueError("Duplicate asset symbols were found.")

    returns = returns.apply(pd.to_numeric, errors="coerce")

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(returns) < 30:
        raise ValueError(
            "At least 30 common daily return observations are required."
        )

    if (returns <= -1).any().any():
        raise ValueError("Asset returns must be greater than -100%.")

    if (returns.std() <= 0).any():
        raise ValueError("Every asset must have positive return volatility.")

    return returns.astype(float)


def validate_single_asset_returns(asset_returns):

    if isinstance(asset_returns, pd.DataFrame):

        if asset_returns.shape[1] != 1:
            raise ValueError(
                "Single-company analysis requires exactly one asset."
            )

        returns = asset_returns.iloc[:, 0].copy()

    elif isinstance(asset_returns, pd.Series):

        returns = asset_returns.copy()

    else:

        raise TypeError(
            "Single-company returns must be a pandas Series "
            "or a one-column DataFrame."
        )

    returns = pd.to_numeric(
        returns,
        errors="coerce"
    )

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(returns) < 30:
        raise ValueError(
            "At least 30 daily return observations are required."
        )

    if (returns <= -1).any():
        raise ValueError("Returns must be greater than -100%.")

    if returns.std() <= 0:
        raise ValueError("The asset must have positive volatility.")

    return returns.astype(float)


def validate_risk_free_rate(risk_free_rate):

    risk_free_rate = float(risk_free_rate)

    if not np.isfinite(risk_free_rate):
        raise ValueError("Risk-free rate must be finite.")

    if risk_free_rate <= -1:
        raise ValueError("Risk-free rate must be greater than -100%.")

    return risk_free_rate


def validate_custom_weights(weights, symbols):

    if not isinstance(weights, dict):
        raise TypeError("Weights must be provided as a dictionary.")

    if set(weights.keys()) != set(symbols):
        raise ValueError(
            "Weights must contain exactly the supplied asset symbols."
        )

    values = np.array(
        [float(weights[symbol]) for symbol in symbols],
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError("Weights contain invalid values.")

    if (values < 0).any():
        raise ValueError("Short positions are not supported.")

    total = values.sum()

    if total <= 0:
        raise ValueError("Total portfolio weight must be positive.")

    return values / total


def validate_max_weight(max_weight, number_of_assets):

    max_weight = float(max_weight)

    if not np.isfinite(max_weight):
        raise ValueError("Maximum weight must be finite.")

    if max_weight <= 0 or max_weight > 1:
        raise ValueError(
            "Maximum weight must be between 0 and 100%."
        )

    if number_of_assets * max_weight < 1 - 1e-10:
        raise ValueError(
            "The maximum weight is too restrictive. "
            "Increase it or select more companies."
        )

    return max_weight


# ==========================================================
# 3. PORTFOLIO MATHEMATICS
# ==========================================================

def calculate_expected_returns(asset_returns):

    daily_returns = asset_returns.mean()

    annual_returns = (
        (1 + daily_returns) ** TRADING_DAYS - 1
    )

    return annual_returns


def calculate_annual_covariance(asset_returns):

    return asset_returns.cov() * TRADING_DAYS


def calculate_max_drawdown(asset_returns):

    returns = pd.Series(asset_returns).dropna()

    if returns.empty:
        return 0.0

    wealth = (1 + returns).cumprod()

    wealth = pd.concat([
        pd.Series([1.0]),
        wealth.reset_index(drop=True)
    ], ignore_index=True)

    running_peak = wealth.cummax()

    drawdown = wealth / running_peak - 1

    return float(drawdown.min())


def calculate_portfolio_metrics(
    weights,
    expected_returns,
    covariance,
    risk_free_rate=0.06
):

    weights = np.asarray(weights, dtype=float)

    expected_returns = np.asarray(
        expected_returns,
        dtype=float
    )

    covariance = np.asarray(
        covariance,
        dtype=float
    )

    portfolio_return = float(
        np.dot(weights, expected_returns)
    )

    portfolio_variance = float(
        weights @ covariance @ weights
    )

    portfolio_volatility = float(
        np.sqrt(max(portfolio_variance, 0))
    )

    if portfolio_volatility > 0:

        sharpe_ratio = (
            portfolio_return - risk_free_rate
        ) / portfolio_volatility

    else:

        sharpe_ratio = 0.0

    return {
        "expected_return": portfolio_return,
        "volatility": portfolio_volatility,
        "sharpe_ratio": float(sharpe_ratio),
        "variance": portfolio_variance
    }


def create_allocation_dataframe(
    symbols,
    weights,
    investment_amount=None
):

    allocation = pd.DataFrame({
        "Symbol": symbols,
        "Weight": weights,
        "Weight (%)": np.asarray(weights) * 100
    })

    if investment_amount is not None:

        allocation["Investment Amount (INR)"] = (
            np.asarray(weights) * float(investment_amount)
        )

    return allocation


# ==========================================================
# 4. SINGLE COMPANY ANALYSIS
# ==========================================================

def calculate_single_stock_analysis(
    asset_returns,
    investment_amount=None,
    latest_price=None,
    risk_free_rate=0.06
):

    returns = validate_single_asset_returns(asset_returns)

    risk_free_rate = validate_risk_free_rate(
        risk_free_rate
    )

    daily_mean = returns.mean()

    annual_return = (
        (1 + daily_mean) ** TRADING_DAYS - 1
    )

    annual_volatility = (
        returns.std() * np.sqrt(TRADING_DAYS)
    )

    if annual_volatility > 0:

        sharpe_ratio = (
            annual_return - risk_free_rate
        ) / annual_volatility

    else:

        sharpe_ratio = 0.0

    wealth = (1 + returns).cumprod()

    total_historical_return = float(
        wealth.iloc[-1] - 1
    )

    maximum_drawdown = calculate_max_drawdown(returns)

    result = {
        "observations": len(returns),
        "annual_return": float(annual_return),
        "annual_volatility": float(annual_volatility),
        "sharpe_ratio": float(sharpe_ratio),
        "historical_total_return": total_historical_return,
        "maximum_drawdown": maximum_drawdown,
        "best_daily_return": float(returns.max()),
        "worst_daily_return": float(returns.min()),
        "investment_amount": None,
        "latest_price": None,
        "estimated_shares": None,
        "remaining_cash": None
    }

    if investment_amount is not None:

        investment_amount = float(investment_amount)

        if not np.isfinite(investment_amount) or investment_amount <= 0:
            raise ValueError("Investment amount must be positive.")

        result["investment_amount"] = investment_amount

    if latest_price is not None:

        latest_price = float(latest_price)

        if not np.isfinite(latest_price) or latest_price <= 0:
            raise ValueError("Latest price must be positive.")

        result["latest_price"] = latest_price

        if investment_amount is not None:

            shares = int(investment_amount // latest_price)

            result["estimated_shares"] = shares

            result["remaining_cash"] = (
                investment_amount - shares * latest_price
            )

    return result


# ==========================================================
# 5. DIFFERENT RUPEE AMOUNTS TO PORTFOLIO WEIGHTS
# ==========================================================

def calculate_amount_based_weights(
    investment_amounts,
    symbols=None
):

    if not isinstance(investment_amounts, dict):
        raise TypeError(
            "Investment amounts must be provided as a dictionary."
        )

    if not investment_amounts:
        raise ValueError("Investment amounts cannot be empty.")

    amounts = {}

    for symbol, amount in investment_amounts.items():

        symbol = str(symbol).strip().upper()

        amount = float(amount)

        if not np.isfinite(amount) or amount < 0:
            raise ValueError(
                f"Invalid investment amount for {symbol}."
            )

        amounts[symbol] = amount

    if symbols is not None:

        symbols = [
            str(symbol).strip().upper()
            for symbol in symbols
        ]

        if set(amounts.keys()) != set(symbols):
            raise ValueError(
                "Investment amounts must match the selected companies."
            )

        amounts = {
            symbol: amounts[symbol]
            for symbol in symbols
        }

    total_amount = sum(amounts.values())

    if total_amount <= 0:
        raise ValueError(
            "Total investment amount must be greater than zero."
        )

    weights = {
        symbol: amount / total_amount
        for symbol, amount in amounts.items()
    }

    return {
        "investment_amounts": amounts,
        "total_investment": float(total_amount),
        "weights": weights
    }


def calculate_amount_based_portfolio(
    asset_returns,
    investment_amounts,
    risk_free_rate=0.06
):

    returns = validate_returns_data(asset_returns)

    symbols = list(returns.columns)

    amount_report = calculate_amount_based_weights(
        investment_amounts,
        symbols
    )

    weights = validate_custom_weights(
        amount_report["weights"],
        symbols
    )

    expected_returns = calculate_expected_returns(
        returns
    ).values

    covariance = calculate_annual_covariance(
        returns
    ).values

    metrics = calculate_portfolio_metrics(
        weights,
        expected_returns,
        covariance,
        risk_free_rate
    )

    allocation = create_allocation_dataframe(
        symbols,
        weights,
        amount_report["total_investment"]
    )

    allocation["Investment Amount (INR)"] = [
        amount_report["investment_amounts"][symbol]
        for symbol in symbols
    ]

    return {
        "strategy": "Amount Based Portfolio",
        "weights": dict(zip(symbols, weights)),
        "allocation": allocation,
        "investment_amounts": amount_report["investment_amounts"],
        "total_investment": amount_report["total_investment"],
        **metrics
    }


# ==========================================================
# 6. EQUAL WEIGHT PORTFOLIO
# ==========================================================

def calculate_equal_weight_portfolio(asset_returns):

    returns = validate_returns_data(asset_returns)

    symbols = list(returns.columns)

    weights = np.repeat(
        1 / len(symbols),
        len(symbols)
    )

    expected_returns = calculate_expected_returns(returns)

    covariance = calculate_annual_covariance(returns)

    metrics = calculate_portfolio_metrics(
        weights,
        expected_returns,
        covariance
    )

    allocation = create_allocation_dataframe(
        symbols,
        weights
    )

    return {
        "strategy": "Equal Weight",
        "weights": dict(zip(symbols, weights)),
        "allocation": allocation,
        **metrics
    }


# ==========================================================
# 7. OPTIMIZATION OBJECTIVES
# ==========================================================

def minimum_volatility_objective(weights, covariance):

    return float(weights @ covariance @ weights)


def negative_sharpe_objective(
    weights,
    expected_returns,
    covariance,
    risk_free_rate
):

    metrics = calculate_portfolio_metrics(
        weights,
        expected_returns,
        covariance,
        risk_free_rate
    )

    return -metrics["sharpe_ratio"]


def risk_parity_objective(weights, covariance):

    portfolio_variance = weights @ covariance @ weights

    portfolio_volatility = np.sqrt(
        max(portfolio_variance, 1e-16)
    )

    marginal_risk = (
        covariance @ weights
    ) / portfolio_volatility

    component_risk = weights * marginal_risk

    risk_contributions = (
        component_risk / portfolio_volatility
    )

    target_contribution = 1 / len(weights)

    return float(
        np.sum(
            (risk_contributions - target_contribution) ** 2
        )
    )


# ==========================================================
# 8. GENERIC PORTFOLIO OPTIMIZER
# ==========================================================

def optimize_portfolio(
    asset_returns,
    objective="maximum_sharpe",
    risk_free_rate=0.06,
    max_weight=1.0,
    initial_weights=None
):

    returns = validate_returns_data(asset_returns)

    risk_free_rate = validate_risk_free_rate(
        risk_free_rate
    )

    symbols = list(returns.columns)

    number_of_assets = len(symbols)

    max_weight = validate_max_weight(
        max_weight,
        number_of_assets
    )

    expected_returns = calculate_expected_returns(
        returns
    ).values

    covariance = calculate_annual_covariance(
        returns
    ).values

    if initial_weights is None:

        starting_weights = np.repeat(
            1 / number_of_assets,
            number_of_assets
        )

    else:

        starting_weights = np.asarray(
            initial_weights,
            dtype=float
        )

        if len(starting_weights) != number_of_assets:
            raise ValueError(
                "Initial weights do not match the number of assets."
            )

        if not np.isfinite(starting_weights).all():
            raise ValueError("Initial weights contain invalid values.")

        if (starting_weights < 0).any():
            raise ValueError("Initial weights cannot be negative.")

        if starting_weights.sum() <= 0:
            raise ValueError("Initial weights must have a positive total.")

        starting_weights = starting_weights / starting_weights.sum()

        # Project the starting allocation onto the permitted weight limits.
        starting_weights = np.minimum(
            starting_weights,
            max_weight
        )

        for _ in range(1000):

            difference = 1.0 - starting_weights.sum()

            if abs(difference) < 1e-10:
                break

            if difference > 0:

                available = starting_weights < max_weight - 1e-10

                if not available.any():
                    break

                starting_weights[available] += (
                    difference / available.sum()
                )

            else:

                available = starting_weights > 1e-10

                if not available.any():
                    break

                reduction = min(
                    -difference,
                    starting_weights[available].sum()
                )

                starting_weights[available] -= (
                    reduction / available.sum()
                )

    bounds = tuple(
        (0.0, max_weight)
        for _ in range(number_of_assets)
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1
        }
    ]

    if objective == "minimum_volatility":

        objective_function = lambda weights: (
            minimum_volatility_objective(
                weights,
                covariance
            )
        )

    elif objective == "maximum_sharpe":

        objective_function = lambda weights: (
            negative_sharpe_objective(
                weights,
                expected_returns,
                covariance,
                risk_free_rate
            )
        )

    elif objective == "risk_parity":

        objective_function = lambda weights: (
            risk_parity_objective(
                weights,
                covariance
            )
        )

    else:

        raise ValueError(
            "Objective must be minimum_volatility, "
            "maximum_sharpe or risk_parity."
        )

    result = minimize(
        objective_function,
        starting_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 2000,
            "ftol": 1e-10
        }
    )

    if not result.success:
        raise RuntimeError(
            f"Portfolio optimization failed: {result.message}"
        )

    optimized_weights = np.clip(
        np.asarray(result.x, dtype=float),
        0,
        max_weight
    )

    if optimized_weights.sum() <= 0:
        raise RuntimeError("Optimization returned invalid weights.")

    optimized_weights /= optimized_weights.sum()

    if np.any(optimized_weights > max_weight + 1e-6):
        raise RuntimeError(
            "Optimized weights violated the maximum weight constraint."
        )

    metrics = calculate_portfolio_metrics(
        optimized_weights,
        expected_returns,
        covariance,
        risk_free_rate
    )

    allocation = create_allocation_dataframe(
        symbols,
        optimized_weights
    )

    return {
        "strategy": objective,
        "weights": dict(zip(symbols, optimized_weights)),
        "allocation": allocation,
        **metrics,
        "optimization_success": bool(result.success),
        "optimization_message": str(result.message)
    }


# ==========================================================
# 9. INDIVIDUAL OPTIMIZATION STRATEGIES
# ==========================================================

def calculate_minimum_volatility_portfolio(
    asset_returns,
    max_weight=1.0
):

    return optimize_portfolio(
        asset_returns=asset_returns,
        objective="minimum_volatility",
        max_weight=max_weight
    )


def calculate_maximum_sharpe_portfolio(
    asset_returns,
    risk_free_rate=0.06,
    max_weight=1.0
):

    return optimize_portfolio(
        asset_returns=asset_returns,
        objective="maximum_sharpe",
        risk_free_rate=risk_free_rate,
        max_weight=max_weight
    )


def calculate_risk_parity_portfolio(
    asset_returns,
    max_weight=1.0
):

    return optimize_portfolio(
        asset_returns=asset_returns,
        objective="risk_parity",
        max_weight=max_weight
    )


# ==========================================================
# 10. CUSTOM WEIGHT PORTFOLIO
# ==========================================================

def calculate_custom_weight_portfolio(
    asset_returns,
    custom_weights,
    risk_free_rate=0.06
):

    returns = validate_returns_data(asset_returns)

    symbols = list(returns.columns)

    weights = validate_custom_weights(
        custom_weights,
        symbols
    )

    expected_returns = calculate_expected_returns(
        returns
    ).values

    covariance = calculate_annual_covariance(
        returns
    ).values

    metrics = calculate_portfolio_metrics(
        weights,
        expected_returns,
        covariance,
        risk_free_rate
    )

    allocation = create_allocation_dataframe(
        symbols,
        weights
    )

    return {
        "strategy": "Custom Weights",
        "weights": dict(zip(symbols, weights)),
        "allocation": allocation,
        **metrics
    }


# ==========================================================
# 11. PORTFOLIO HEALTH AND DIVERSIFICATION ANALYSIS
# ==========================================================

def calculate_portfolio_diagnostics(
    asset_returns,
    weights,
    investment_amount=None,
    concentration_warning=0.35,
    high_correlation_threshold=0.75
):

    returns = validate_returns_data(asset_returns)

    symbols = list(returns.columns)

    normalized_weights = validate_custom_weights(
        weights,
        symbols
    )

    weight_series = pd.Series(
        normalized_weights,
        index=symbols
    )

    correlation = returns.corr()

    covariance = calculate_annual_covariance(returns)

    portfolio_variance = float(
        normalized_weights @ covariance.values @ normalized_weights
    )

    portfolio_volatility = np.sqrt(
        max(portfolio_variance, 0)
    )

    marginal_risk = (
        covariance.values @ normalized_weights
    )

    component_risk = (
        normalized_weights * marginal_risk
    )

    if portfolio_variance > 1e-16:

        risk_contribution_pct = (
            component_risk / portfolio_variance
        ) * 100

    else:

        risk_contribution_pct = np.zeros(len(symbols))

    risk_table = pd.DataFrame({
        "Symbol": symbols,
        "Portfolio Weight (%)": normalized_weights * 100,
        "Risk Contribution (%)": risk_contribution_pct
    })

    risk_table = risk_table.sort_values(
        "Risk Contribution (%)",
        ascending=False
    )

    largest_weight = float(weight_series.max())

    hhi = float(np.sum(normalized_weights ** 2))

    effective_assets = (
        1 / hhi if hhi > 0 else 0
    )

    average_correlation = (
        correlation.values.sum() - len(symbols)
    ) / (
        len(symbols) * (len(symbols) - 1)
    )

    high_correlation_pairs = []

    for i in range(len(symbols)):

        for j in range(i + 1, len(symbols)):

            value = float(correlation.iloc[i, j])

            if value >= high_correlation_threshold:

                high_correlation_pairs.append({
                    "Asset 1": symbols[i],
                    "Asset 2": symbols[j],
                    "Correlation": value
                })

    suggestions = []

    if largest_weight >= concentration_warning:

        largest_symbol = weight_series.idxmax()

        suggestions.append(
            f"{largest_symbol} represents "
            f"{largest_weight:.1%} of the portfolio. "
            "Review the concentration risk."
        )

    if effective_assets < min(3, len(symbols)):

        suggestions.append(
            "The portfolio has a relatively low effective number "
            "of holdings. Review diversification."
        )

    if high_correlation_pairs:

        suggestions.append(
            "Some selected companies have high historical correlation. "
            "They may react similarly during market movements."
        )

    if not suggestions:

        suggestions.append(
            "No major concentration warning was detected "
            "using the selected thresholds."
        )

    result = {
        "largest_weight": largest_weight,
        "concentration_index": hhi,
        "effective_number_of_assets": effective_assets,
        "average_correlation": float(average_correlation),
        "portfolio_volatility": float(portfolio_volatility),
        "correlation_matrix": correlation,
        "risk_contributions": risk_table,
        "high_correlation_pairs": pd.DataFrame(
            high_correlation_pairs,
            columns=["Asset 1", "Asset 2", "Correlation"]
        ),
        "suggestions": suggestions
    }

    if investment_amount is not None:

        investment_amount = float(investment_amount)

        if not np.isfinite(investment_amount) or investment_amount <= 0:
            raise ValueError("Investment amount must be positive.")

        result["investment_amount"] = investment_amount

        result["asset_allocations"] = pd.DataFrame({
            "Symbol": symbols,
            "Weight (%)": normalized_weights * 100,
            "Investment Amount (INR)": (
                normalized_weights * investment_amount
            )
        })

    return result


# ==========================================================
# 12. ALTERNATIVE PORTFOLIO SCENARIOS
# ==========================================================

def generate_alternative_portfolio_scenarios(
    asset_returns,
    current_weights,
    risk_free_rate=0.06,
    max_weight=0.40
):

    returns = validate_returns_data(asset_returns)

    symbols = list(returns.columns)

    current = calculate_custom_weight_portfolio(
        returns,
        current_weights,
        risk_free_rate
    )

    strategies = [
        current
    ]

    strategy_functions = [
        (
            "Minimum Volatility",
            lambda: calculate_minimum_volatility_portfolio(
                returns,
                max_weight=max_weight
            )
        ),
        (
            "Maximum Sharpe",
            lambda: calculate_maximum_sharpe_portfolio(
                returns,
                risk_free_rate=risk_free_rate,
                max_weight=max_weight
            )
        ),
        (
            "Risk Parity",
            lambda: calculate_risk_parity_portfolio(
                returns,
                max_weight=max_weight
            )
        )
    ]

    errors = []

    for name, function in strategy_functions:

        try:

            scenario = function()

            scenario["strategy"] = name

            strategies.append(scenario)

        except (ValueError, RuntimeError) as error:

            errors.append({
                "Strategy": name,
                "Reason": str(error)
            })

    comparison = pd.DataFrame([
        {
            "Strategy": result["strategy"],
            "Expected Return (%)": (
                result["expected_return"] * 100
            ),
            "Volatility (%)": (
                result["volatility"] * 100
            ),
            "Sharpe Ratio": result["sharpe_ratio"]
        }
        for result in strategies
    ])

    allocation_comparison = pd.DataFrame({
        "Symbol": symbols
    })

    for scenario in strategies:

        allocation_comparison[
            scenario["strategy"]
        ] = [
            scenario["weights"][symbol] * 100
            for symbol in symbols
        ]

    return {
        "scenarios": strategies,
        "comparison": comparison,
        "allocation_comparison": allocation_comparison,
        "errors": errors
    }


# ==========================================================
# 13. EFFICIENT FRONTIER
# ==========================================================

def calculate_efficient_frontier(
    asset_returns,
    points=30,
    max_weight=1.0
):

    returns = validate_returns_data(asset_returns)

    points = int(points)

    if points < 5 or points > 200:
        raise ValueError(
            "Efficient frontier points must be between 5 and 200."
        )

    symbols = list(returns.columns)

    number_of_assets = len(symbols)

    max_weight = validate_max_weight(
        max_weight,
        number_of_assets
    )

    expected_returns = calculate_expected_returns(
        returns
    ).values

    covariance = calculate_annual_covariance(
        returns
    ).values

    bounds = tuple(
        (0.0, max_weight)
        for _ in range(number_of_assets)
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1
        }
    ]

    starting_weights = np.repeat(
        1 / number_of_assets,
        number_of_assets
    )

    minimum_result = minimize(
        lambda weights: np.dot(weights, expected_returns),
        starting_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    maximum_result = minimize(
        lambda weights: -np.dot(weights, expected_returns),
        starting_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if not minimum_result.success or not maximum_result.success:
        raise RuntimeError(
            "Unable to calculate feasible return limits for the frontier."
        )

    min_return = float(
        np.dot(minimum_result.x, expected_returns)
    )

    max_return = float(
        np.dot(maximum_result.x, expected_returns)
    )

    target_returns = np.linspace(
        min_return,
        max_return,
        points
    )

    frontier_results = []

    for target_return in target_returns:

        target_constraints = constraints + [
            {
                "type": "eq",
                "fun": lambda weights, target=target_return: (
                    np.dot(weights, expected_returns) - target
                )
            }
        ]

        result = minimize(
            minimum_volatility_objective,
            starting_weights,
            args=(covariance,),
            method="SLSQP",
            bounds=bounds,
            constraints=target_constraints,
            options={
                "maxiter": 2000,
                "ftol": 1e-10
            }
        )

        if result.success:

            weights = np.clip(
                result.x,
                0,
                max_weight
            )

            if weights.sum() <= 0:
                continue

            weights /= weights.sum()

            metrics = calculate_portfolio_metrics(
                weights,
                expected_returns,
                covariance
            )

            frontier_results.append({
                "Expected Return (%)": (
                    metrics["expected_return"] * 100
                ),
                "Volatility (%)": (
                    metrics["volatility"] * 100
                ),
                "Sharpe Ratio": metrics["sharpe_ratio"],
                "Weights": dict(zip(symbols, weights))
            })

    if not frontier_results:
        raise RuntimeError(
            "Unable to generate efficient frontier."
        )

    return pd.DataFrame(frontier_results)


# ==========================================================
# 14. COMPARE PORTFOLIO STRATEGIES
# ==========================================================

def compare_portfolio_strategies(
    asset_returns,
    risk_free_rate=0.06,
    max_weight=1.0
):

    returns = validate_returns_data(asset_returns)

    strategies = [
        calculate_equal_weight_portfolio(returns),

        calculate_minimum_volatility_portfolio(
            returns,
            max_weight=max_weight
        ),

        calculate_maximum_sharpe_portfolio(
            returns,
            risk_free_rate=risk_free_rate,
            max_weight=max_weight
        ),

        calculate_risk_parity_portfolio(
            returns,
            max_weight=max_weight
        )
    ]

    comparison = pd.DataFrame([
        {
            "Strategy": result["strategy"],
            "Expected Return (%)": (
                result["expected_return"] * 100
            ),
            "Volatility (%)": (
                result["volatility"] * 100
            ),
            "Sharpe Ratio": result["sharpe_ratio"]
        }
        for result in strategies
    ])

    return {
        "strategies": strategies,
        "comparison": comparison
    }


# ==========================================================
# 15. COMPLETE OPTIMIZATION REPORT
# ==========================================================

def generate_optimization_report(
    asset_returns,
    risk_free_rate=0.06,
    max_weight=1.0,
    frontier_points=30
):

    returns = validate_returns_data(asset_returns)

    comparison_report = compare_portfolio_strategies(
        asset_returns=returns,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight
    )

    frontier = calculate_efficient_frontier(
        asset_returns=returns,
        points=frontier_points,
        max_weight=max_weight
    )

    return {
        "asset_symbols": list(returns.columns),
        "observations": len(returns),
        "risk_free_rate": risk_free_rate,
        "max_weight": max_weight,
        "strategies": comparison_report["strategies"],
        "comparison": comparison_report["comparison"],
        "efficient_frontier": frontier
    }
