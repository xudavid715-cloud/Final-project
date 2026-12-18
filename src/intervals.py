"""80% prediction intervals calibrated on out-of-sample CV residuals.

Demand grew between 2011 and 2012, so additive errors from early folds would
be too narrow later. Errors are measured on the log scale instead:
    r = log(actual + 1) - log(forecast + 1)
For each method and each hour-by-day-type cell (48 cells), the 10th and 90th
percentiles of r become multiplicative bounds on the forecast. Only
cross-validation residuals are used, so the test quarter stays untouched;
its empirical coverage is reported as an honest check.
"""
import numpy as np
import pandas as pd

from src.forecast import METHODS

LOW, HIGH = 0.10, 0.90


def band_quantiles(cv_res, low=LOW, high=HIGH):
    rows = []
    for m in METHODS:
        r = np.log1p(cv_res.cnt) - np.log1p(cv_res[m])
        q = r.groupby([cv_res.hr, cv_res.workingday]).quantile([low, high]).unstack()
        q.columns = ["lo", "hi"]
        q["method"] = m
        rows.append(q.reset_index())
    return pd.concat(rows).set_index(["method", "hr", "workingday"])


def bounds(point, hr, workingday, method, bands):
    keys = pd.MultiIndex.from_arrays([[method] * len(point), hr, workingday])
    q = bands.reindex(keys)
    lo = np.expm1(np.log1p(point) + q.lo.to_numpy()).clip(min=0)
    hi = np.expm1(np.log1p(point) + q.hi.to_numpy())
    return np.asarray(lo), np.asarray(hi)


def coverage(pred, test, bands):
    out = {}
    for m in METHODS:
        lo, hi = bounds(pred[m].to_numpy(), test.hr.to_numpy(), test.workingday.to_numpy(), m, bands)
        inside = (test.cnt.to_numpy() >= lo) & (test.cnt.to_numpy() <= hi)
        out[m] = {"Coverage (target 0.80)": inside.mean(),
                  "Below lower bound": (test.cnt.to_numpy() < lo).mean(),
                  "Above upper bound": (test.cnt.to_numpy() > hi).mean(),
                  "Median width": np.median(hi - lo)}
    return pd.DataFrame(out).T
