# How busy will tomorrow be? Forecasting hourly Capital Bikeshare rentals

**David Xu · ECON 3916 Final Project · Northeastern University · December 2026**

| | |
|---|---|
| **Live dashboard** | [PASTE YOUR STREAMLIT LINK HERE](https://bikeshare-forecast-xu.streamlit.app/) |
| **3-minute video** | https://youtu.be/3EuhJj_eiyQ |
| **Report (PDF)** | [Final_Report.pdf](Final_Report.pdf) (also submitted on Canvas) |

## The question

At the end of each day, how accurately can a Capital Bikeshare shift supervisor
predict systemwide rentals for **each hour of tomorrow**, and is that accurate enough
to decide when crews who move bikes between stations should start and finish?

This is a **prediction** question, not a causal one. The models learn which
patterns forecast demand (time of day, day type, last week's count); they say
nothing about what *causes* people to ride, and the feature importances below
must not be read as effects.

## Headline result

![Test MAE with 95% intervals](figures/headline_mae.png)

On the held-out test quarter (October–December 2012, 2,168 hours never used for fitting):

| Method | CV MAE (4 quarters, mean ± SD) | Test MAE [95% CI] | Busy hours under-forecast |
|---|---|---|---|
| Weekly rule: repeat the same hour last week | 55.6 ± 4.5 | 70.1 [57.2, 83.6] | 59% |
| Random forest | 64.7 ± 6.8 | **68.8** [61.2, 76.3] | 74% |
| Poisson regression | 70.7 ± 19.3 | 77.1 [69.9, 84.0] | 94% |

*MAE = mean absolute error, rentals per hour. Intervals: 3,000 paired 7-day block bootstrap resamples of the test quarter. Busy hours = at or above 552 rentals, the training 95th percentile (179 test hours).*

The forest's test MAE is 1.3 rentals per hour lower than the weekly rule, **95% CI −6.0 to +9.5**:
the improvement is not distinguishable from zero, the weekly rule won every
cross-validation quarter, and the forest under-forecasts more of the busy hours that matter most.

**Recommendation:** schedule crews from the weekly rule, run the forest alongside it,
and switch only if the forest wins on new data *without* missing more peaks.
Re-run the evaluation on recent trip data before using this for real shifts.

## Reproduce it (about 2 minutes)

Python 3.12 is what was tested (Streamlit Community Cloud's default).

```bash
git clone https://github.com/xudavid715-cloud/Final-project.git
cd Final-project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python evaluate.py        # prints every number above and writes results/*.csv (~10 s)
python make_figure.py     # rebuilds figures/headline_mae.png
streamlit run app.py      # opens the dashboard at http://localhost:8501
```

`python evaluate.py` should print, among other lines:

```
Test MAE with 95% block-bootstrap intervals
                     Observed  0.025  0.975
Last week               70.13  57.20  83.64
Poisson                 77.05  69.87  83.99
Forest                  68.84  61.23  76.27
Gain over last week      1.29  -5.99   9.50
```

All randomness is seeded (`SEED = 42`), so the numbers are identical on every run.

## How it works

- **Data:** `data/hour.csv`, the UCI Bike Sharing hourly file (17,379 hours, 2011–2012). See [`data/README.md`](data/README.md).
- **Split:** chronological. Training: Jan 2011 – Sep 2012. Test: Oct – Dec 2012, scored once.
- **Inputs (all known the evening before):** hour, weekday, month, holiday, working-day flag, an hour × working-day category, and the count at the same clock hour seven days earlier. The lag is matched by timestamp because 125 hours are missing from the file; a missing lag uses the training median for that hour and day type and is flagged.
- **Excluded:** `casual` + `registered` (they sum to the target) and observed weather (unknown at scheduling time).
- **Models:** Poisson regression (one-hot calendar + hour × workday) and a random forest (120 trees, min 5 rows per leaf), compared with the weekly rule.
- **Validation:** expanding-window cross-validation over four quarters (Q4 2011 – Q3 2012), refitting all preprocessing in each fold.
- **Dashboard uncertainty:** 80% prediction bands per method and per hour × day type, built from out-of-sample cross-validation errors on the log scale. On the test quarter they cover 75–78% of hours (79% outside Thanksgiving and Christmas week) and 88–96% of busy hours. See `results/interval_coverage.csv`.

## Repository layout

```
app.py               Streamlit dashboard
evaluate.py          Reproduces every reported number -> results/
make_figure.py       Headline figure -> figures/
src/forecast.py      Data loading, features, models, CV, bootstrap
src/intervals.py     Calibrated 80% prediction bands
data/hour.csv        UCI Bike Sharing hourly data (CC BY 4.0)
notebooks/           Milestones 1–3: proposal, EDA, modeling
results/             CSV outputs of evaluate.py (metrics, CIs, coverage, busy-hour flag rule)
figures/             Images used in the README and report
requirements.txt     Pinned dependencies
```

## When this will fail

- **Holidays and disrupted weeks:** every method leans on last week's count (87% of the forest's split importance). Thanksgiving and Christmas week fell far below forecast. The dashboard's slider lets a supervisor correct for an unusual prior week.
- **Old data:** demand patterns are from 2011–2012; the system is much larger today.
- **Systemwide only:** the forecast says *when* crews are needed, not *which stations*.
- **Monitor:** weekly MAE and the share of busy hours under-forecast, for the weekly rule and the forest side by side, and how often actuals fall outside the band.

## Questions

Open a GitHub Issue on this repository. Peer questions are answered and closed there.

## Data citation

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

AI assistance (Claude) was used for parts of this project, as permitted by the course's Co-Pilot policy; see the AI methodology appendix submitted with the report.
