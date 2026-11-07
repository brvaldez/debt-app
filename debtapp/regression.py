"""Q3: what drives card delinquency. OLS with Newey-West (HAC) errors."""

from dataclasses import dataclass

import pandas as pd
import statsmodels.api as sm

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
    result: RegressionResult, df: pd.DataFrame, predictors: list[str]
) -> pd.Series:
    """Effect of a 1 standard deviation move in each predictor, in target SDs."""
    sd_y = result.actual.std()
    window = df.loc[result.actual.index.min() : result.actual.index.max()]
    return pd.Series(
        {p: result.coef[p] * window[p].std() / sd_y for p in predictors}
    )
