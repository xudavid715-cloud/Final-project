# Data

`hour.csv` is the unmodified hourly file from the Bike Sharing Dataset
(Hadi Fanaee-T, UCI Machine Learning Repository, https://doi.org/10.24432/C5W894),
licensed CC BY 4.0. 17,379 rows, 1 Jan 2011 – 31 Dec 2012, one row per observed
systemwide hour in Washington, D.C.

A copy is committed so the dashboard and `evaluate.py` do not depend on the UCI
server being up. If this file is deleted, `src/forecast.py` downloads the same
file from UCI automatically.

Columns used: `dteday`, `hr`, `weekday`, `mnth`, `holiday`, `workingday`, `cnt`.
Deliberately not used: `casual` and `registered` (they add up to the target) and
the weather columns (tomorrow's observed weather is unknown when crews are scheduled).
