import numpy as np
import pandas as pd
import pytest

from core import performance_engine as pe

P = pd.Series([100.0, 110.0, 99.0])


def test_total_return():
    assert pe.total_return(P) == pytest.approx(-0.01)


def test_volatility():
    # returns +10% and -10%: sample std = sqrt(0.02)
    assert pe.annualised_volatility(P) == pytest.approx(np.sqrt(0.02 * 252))


def test_sharpe_with_zero_mean():
    assert pe.sharpe_ratio(P, 0.0) == pytest.approx(0.0)


def test_drawdown():
    assert pe.drawdown(P).min() == pytest.approx(-0.10)


def test_duplicate_dates_rejected():
    df = pd.DataFrame({"date": ["2025-01-01"] * 3, "close": [1, 2, 3]})
    with pytest.raises(ValueError):
        pe.clean_prices(df)
