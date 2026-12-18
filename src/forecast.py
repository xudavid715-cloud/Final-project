"""Shared data loading, features and models for the Capital Bikeshare forecast.

Every number in the README, report and dashboard comes from these functions.
The logic is identical to notebooks/ECON3916_Milestone_3_Modeling.ipynb.
"""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CUTOFF = pd.Timestamp("2012-10-01")
UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
LOCAL_CSV = Path(__file__).resolve().parent.parent / "data" / "hour.csv"
CALENDAR = ["hr", "weekday", "mnth", "holiday", "workingday"]
METHODS = ["Last week", "Poisson", "Forest"]


def load_hourly():
    """Read hour.csv from the repo copy, or from UCI if the copy is absent."""
    if LOCAL_CSV.exists():
        data = pd.read_csv(LOCAL_CSV)
    else:
        with urlopen(UCI_URL, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
            with archive.open("hour.csv") as file:
                data = pd.read_csv(file)
    data.index = pd.to_datetime(data.dteday) + pd.to_timedelta(data.hr, unit="h")
    data = data.sort_index()
    assert data.index.is_unique and data.cnt.notna().all()
    return data


def split(data):
    """Chronological split: training before 1 Oct 2012, test after."""
    train, test = data.loc[data.index < CUTOFF], data.loc[data.index >= CUTOFF]
    assert train.index.max() < CUTOFF <= test.index.min()
    return train, test


def features(history, rows):
    """Forecast-time inputs: calendar fields plus the count 7 days earlier.

    The lag is matched by timestamp (not by shifting 168 rows) because 125
    clock hours are absent. A missing lag is filled with the training median
    for the same hour and day type and flagged in `missing_lag`.
    """
    x = rows[CALENDAR].copy()
    times = rows.index - pd.Timedelta(days=7)
    assert (times < rows.index.normalize()).all()
    past = pd.concat([history, rows]) if rows is not history else history
    x["weekly"] = past.cnt.reindex(times).to_numpy()
    x["missing_lag"] = x.weekly.isna().astype(int)
    medians = history.groupby(["hr", "workingday"]).cnt.median()
    keys = pd.MultiIndex.from_frame(x[["hr", "workingday"]])
    fallback = pd.Series(medians.reindex(keys).to_numpy(), index=x.index)
    x["weekly"] = x.weekly.fillna(fallback)
    x["hour_type"] = x.hr + 24 * x.workingday
    assert x.notna().all().all()
    return x


def fit_models(history):
    """Fit Poisson regression and the random forest on `history`."""
    x = features(history, history)
    transform = ColumnTransformer([
        ("calendar", OneHotEncoder(handle_unknown="ignore"), CALENDAR + ["hour_type"]),
        ("counts", StandardScaler(), ["weekly", "missing_lag"]),
    ])
    poisson = make_pipeline(transform, PoissonRegressor(alpha=0.1, max_iter=1000))
    forest = RandomForestRegressor(n_estimators=120, min_samples_leaf=5,
                                   random_state=SEED, n_jobs=2)
    poisson.fit(x, history.cnt)
    forest.fit(x, history.cnt)
    return poisson, forest


def predict(models, history, future):
    """Forecasts from all three methods for the rows in `future`."""
    poisson, forest = models
    z = features(history, future)
    preds = pd.DataFrame({"Last week": z.weekly, "Poisson": poisson.predict(z),
                          "Forest": forest.predict(z)}, index=z.index)
    assert np.isfinite(preds).all().all() and (preds >= 0).all().all()
    return preds, z


def compare(history, future):
    assert history.index.max() < future.index.min()
    models = fit_models(history)
    preds, z = predict(models, history, future)
    return preds, models[1], z


def cv_folds(train):
    """Expanding-window CV: four quarterly folds, Oct 2011 to Sep 2012.

    Returns the per-fold MAE table and every out-of-sample residual, which
    the dashboard uses to calibrate its prediction intervals.
    """
    rows, residuals = [], []
    for start in pd.date_range("2011-10-01", periods=4, freq="QS"):
        end = start + pd.DateOffset(months=3)
        history = train.loc[train.index < start]
        valid = train.loc[(train.index >= start) & (train.index < end)]
        preds, _, z = compare(history, valid)
        err = preds.sub(valid.cnt, axis=0)
        rows.append({"Validation": str(start.to_period("Q")), "Train rows": len(history),
                     "Validation rows": len(valid), **err.abs().mean().to_dict()})
        res = valid[["cnt", "hr", "workingday"]].join(preds)
        res["missing_lag"] = z.missing_lag
        residuals.append(res)
    return pd.DataFrame(rows).set_index("Validation"), pd.concat(residuals)


def block_bootstrap(loss, start, end, reps=3000, block=7, seed=SEED):
    """Paired circular block bootstrap of MAE over calendar days."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    daily = loss.groupby(loss.index.normalize()).sum().reindex(days, fill_value=0)
    hours = loss.groupby(loss.index.normalize()).size().reindex(days, fill_value=0)
    starts = rng.integers(0, len(days), size=(reps, int(np.ceil(len(days) / block))))
    blocks = (starts[:, :, None] + np.arange(block)) % len(days)
    idx = blocks.reshape(len(starts), -1)[:, :len(days)]
    boot = daily.to_numpy()[idx].sum(axis=1) / hours.to_numpy()[idx].sum(axis=1)[:, None]
    return pd.DataFrame(boot, columns=loss.columns)
