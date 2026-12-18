"""Reproduce every headline number: `python evaluate.py` (about 1 minute).

Writes results/cv_folds.csv, results/test_metrics.csv, results/bootstrap_ci.csv
and results/interval_coverage.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.forecast import CUTOFF, METHODS, block_bootstrap, compare, cv_folds, load_hourly, split
from src.intervals import band_quantiles, coverage

out = Path("results")
out.mkdir(exist_ok=True)
data = load_hourly()
train, test = split(data)
print(f"Training: {len(train):,} hours | Test: {len(test):,} hours")

cv, cv_res = cv_folds(train)
summary = cv[METHODS].agg(["mean", "std"]).T
print("\nCross-validated MAE by quarter\n", cv.round(2))
print("\nCV mean and SD\n", summary.round(2))

pred, forest, x_test = compare(train, test)
err = pred.sub(test.cnt, axis=0)
loss = err.abs()
busy_cut = train.cnt.quantile(0.95)
busy = test.cnt >= busy_cut
peak = err.loc[busy]
metrics = pd.DataFrame({
    "CV MAE": summary["mean"], "CV SD": summary["std"],
    "Test MAE": loss.mean(), "Test RMSE": np.sqrt(err.pow(2).mean()),
    "Test R2": [r2_score(test.cnt, pred[m]) for m in METHODS],
    "Busy underforecast %": 100 * (peak < 0).mean(),
    "Mean shortfall if low": -peak.where(peak < 0).mean(),
})
print(f"\nTest set, Oct-Dec 2012 ({busy.sum()} busy hours >= {busy_cut:.0f})\n", metrics.T.round(2))

samples = block_bootstrap(loss, CUTOFF, "2012-12-31")
samples["Gain over last week"] = samples["Last week"] - samples["Forest"]
ci = samples.quantile([0.025, 0.975]).T
ci.insert(0, "Observed", list(loss.mean()) + [loss["Last week"].mean() - loss["Forest"].mean()])
print("\nTest MAE with 95% block-bootstrap intervals\n", ci.round(2))

bands = band_quantiles(cv_res)
cov = coverage(pred, test, bands)
print("\n80% prediction-interval coverage on the test quarter\n", cov.round(3))

# Crew-planning rule: flag an hour if its 80% upper bound reaches the busy threshold.
from src.intervals import bounds
flag_rows = {}
for meth in METHODS:
    lo, hi = bounds(pred[meth].to_numpy(), test.hr.to_numpy(), test.workingday.to_numpy(), meth, bands)
    flag, point_flag, b = hi >= busy_cut, pred[meth].to_numpy() >= busy_cut, busy.to_numpy()
    flag_rows[meth] = {"Busy hours caught, upper bound (%)": 100 * (flag & b).sum() / b.sum(),
                       "Busy hours caught, point forecast (%)": 100 * (point_flag & b).sum() / b.sum(),
                       "Flagged hours per day": flag.sum() / test.index.normalize().nunique(),
                       "Flagged hours actually busy (%)": 100 * (flag & b).sum() / flag.sum()}
flags = pd.DataFrame(flag_rows).T
print("\nFlag hours whose 80% upper bound reaches the busy threshold\n", flags.round(1))
flags.to_csv(out / "busy_flag_rule.csv")

cv.to_csv(out / "cv_folds.csv")
metrics.to_csv(out / "test_metrics.csv")
ci.to_csv(out / "bootstrap_ci.csv")
cov.to_csv(out / "interval_coverage.csv")
