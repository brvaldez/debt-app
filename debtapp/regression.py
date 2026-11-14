"""Q3: what drives card delinquency. OLS with Newey-West (HAC) errors."""

from dataclasses import dataclass

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson

from debtapp.cleaning import common_window


@dataclass
class RegressionResult:
    coef: pd.Series
    pvalues: pd.Series
    conf_int: pd.DataFrame  # columns: lower, upper
    r2: float
    n: int
    start: pd.Timestamp
    end: pd.Timestamp
    fitted: pd.Series
    actual: pd.Series


def fit_delinquency_model(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    lag: int = 0,
    hac_lags: int = 4,
) -> RegressionResult:
    """Regress target on predictors shifted back `lag` quarters.

    Quarterly macro series are autocorrelated, so standard errors use
    Newey-West (HAC) with `hac_lags` lags.
    """
    data = df[[target]].join(df[predictors].shift(lag))
    data = common_window(data, [target, *predictors])
    X = sm.add_constant(data[predictors])
    model = sm.OLS(data[target], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    ci = model.conf_int()
    ci.columns = ["lower", "upper"]
    return RegressionResult(
        coef=model.params,
        pvalues=model.pvalues,
        conf_int=ci,
        r2=float(model.rsquared),
        n=int(model.nobs),
        start=data.index.min(),
        end=data.index.max(),
        fitted=model.fittedvalues,
        actual=data[target],
    )


def standardized_coefs(
    result: RegressionResult, df: pd.DataFrame, predictors: list[str], lag: int = 0
) -> pd.Series:
    """Effect of a 1 standard deviation move in each predictor, in target SDs.

    Pass the same `lag` the model was fitted with, so each predictor's SD is
    measured on the values the model actually used.
    """
    sd_y = result.actual.std()
    used = df[predictors].shift(lag).loc[result.actual.index]
    return pd.Series(
        {p: result.coef[p] * used[p].std() / sd_y for p in predictors}
    )


def residual_autocorrelation(result: RegressionResult) -> float:
    """Durbin-Watson statistic of the residuals: about 2 means no leftover
    pattern; well under 1 means the errors trend, a warning that the fit in
    levels overstates how much the predictors explain."""
    return float(durbin_watson(result.actual - result.fitted))


def fit_changes_model(
    df: pd.DataFrame, target: str, predictors: list[str], lag: int = 0, hac_lags: int = 4
) -> RegressionResult:
    """The same model on quarter-to-quarter changes instead of levels.

    Series that drift together for years give a high R-squared in levels
    whether or not they are related. Changes remove the drift, so this is the
    stricter test of whether the predictors move with delinquency.
    """
    return fit_delinquency_model(df[[target, *predictors]].diff(), target, predictors, lag, hac_lags)
