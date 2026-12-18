"""Capital Bikeshare next-day crew planner (Streamlit).

Run locally:  streamlit run app.py
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.forecast import CUTOFF, METHODS, block_bootstrap, cv_folds, features, fit_models, load_hourly, split
from src.intervals import band_quantiles, bounds, coverage

TEAL, ORANGE, INK = "#087C78", "#B65618", "#263349"
st.set_page_config(page_title="Capital Bikeshare crew planner", page_icon="🚲", layout="centered")


@st.cache_resource(show_spinner="Fitting models on Jan 2011 – Sep 2012 (about 10 seconds, once)…")
def build():
    data = load_hourly()
    train, test = split(data)
    cv, cv_res = cv_folds(train)
    models = fit_models(train)
    z = features(train, test)            # forecast-time inputs for the whole test quarter
    poisson, forest = models
    pred = pd.DataFrame({"Last week": z.weekly, "Poisson": poisson.predict(z),
                         "Forest": forest.predict(z)}, index=z.index)
    bands = band_quantiles(cv_res)
    loss = pred.sub(test.cnt, axis=0).abs()
    boot = block_bootstrap(loss, CUTOFF, "2012-12-31")
    ci = boot.quantile([0.025, 0.975]).T
    ci.insert(0, "Test MAE", loss.mean())
    gain = boot["Last week"] - boot["Forest"]
    return dict(train=train, test=test, models=models, z=z, pred=pred, bands=bands,
                cv=cv, ci=ci, gain=(loss["Last week"].mean() - loss["Forest"].mean(),
                                    *gain.quantile([0.025, 0.975])),
                cov=coverage(pred, test, bands), busy_cut=float(train.cnt.quantile(0.95)))


m = build()
test, z_all = m["test"], m["z"]

st.title("How busy will tomorrow be, hour by hour?")
st.write("A next-day forecast of systemwide Capital Bikeshare rentals, for deciding when "
         "crews who rebalance bikes should start and finish. The shaded band is the range "
         "the actual count fell inside about 4 times in 5 during testing.")

# ---- Controls ---------------------------------------------------------------
c1, c2 = st.columns([1, 1])
day = c1.date_input("Forecast day", value=pd.Timestamp("2012-10-17").date(),
                    min_value=CUTOFF.date(), max_value=pd.Timestamp("2012-12-31").date(),
                    help="The test quarter, Oct–Dec 2012. None of these days were used to fit the models.")
method = c2.radio("Forecast method", METHODS, index=0, horizontal=True,
                  help="Last week repeats the count from the same hour 7 days earlier. "
                       "Poisson and Forest are fitted models that use the calendar and last week's count.")
factor = st.slider("Was last week unusual? Adjust last week's counts", 50, 150, 100, 5, format="%d%%",
                   help="If rain or an event made last week quieter or busier than normal, correct it here. "
                        "Every method leans on last week's count, so this moves the forecast.") / 100

# ---- Forecast for the chosen day -----------------------------------------
rows = test.loc[str(day)]
z = z_all.loc[rows.index].copy()
z["weekly"] = z.weekly * factor
poisson, forest = m["models"]
point = {"Last week": z.weekly.to_numpy(), "Poisson": poisson.predict(z),
         "Forest": forest.predict(z)}[method]
lo, hi = bounds(point, rows.hr.to_numpy(), rows.workingday.to_numpy(), method, m["bands"])
frame = pd.DataFrame({"Hour": rows.hr.to_numpy(), "Forecast": point, "Low": lo, "High": hi,
                      "Actual": rows.cnt.to_numpy()})

kind = "Workday" if rows.workingday.iloc[0] else "Weekend or holiday"
st.subheader(f"{pd.Timestamp(day):%A %d %B %Y} · {kind}")
if len(rows) < 24:
    st.warning(f"{24 - len(rows)} of 24 hours have no record in the source data for this day "
               "(the system may have been closed). Those hours are not forecast or scored.")
if z.missing_lag.any():
    st.warning(f"{int(z.missing_lag.sum())} hour(s) had no count a week earlier, so the forecast falls back "
               "to the training median. In testing, the forest missed these hours by 120 rentals on average: "
               "review them by hand.")

peak = frame.loc[frame.Forecast.idxmax()]
watch = frame.loc[frame.High >= m["busy_cut"], "Hour"]
k1, k2, k3 = st.columns(3)
k1.metric("Busiest forecast hour", f"{int(peak.Hour):02d}:00")
k2.metric("Rentals in that hour", f"{peak.Forecast:,.0f}",
          help="Point forecast. The 80% range is shown beneath.")
k2.caption(f"80% range {peak.Low:,.0f} – {peak.High:,.0f}")
k3.metric("Hours that could be busy", f"{len(watch)}",
          help=f"Hours whose upper bound reaches {m['busy_cut']:.0f} rentals, the busiest 5% of training hours.")
k3.caption(", ".join(f"{h:02d}:00" for h in watch) if len(watch) else "None today")

base = alt.Chart(frame).encode(x=alt.X("Hour:Q", scale=alt.Scale(domain=[0, 23]),
                                       axis=alt.Axis(values=list(range(0, 24, 2)), title="Local hour")))
band = base.mark_area(opacity=0.22, color=TEAL).encode(
    y=alt.Y("Low:Q", title="Rentals per hour"), y2="High:Q",
    tooltip=[alt.Tooltip("Hour:Q"), alt.Tooltip("Low:Q", format=",.0f", title="80% low"),
             alt.Tooltip("High:Q", format=",.0f", title="80% high")])
line = base.mark_line(color=TEAL, strokeWidth=3, point=True).encode(
    y="Forecast:Q", tooltip=[alt.Tooltip("Hour:Q"), alt.Tooltip("Forecast:Q", format=",.0f")])
layers = [band, line]
show_actual = st.toggle("Show what actually happened", value=True)
if show_actual:
    layers.append(base.mark_line(color=INK, strokeDash=[5, 4], point=alt.OverlayMarkDef(color=INK, size=25))
                  .encode(y="Actual:Q", tooltip=[alt.Tooltip("Hour:Q"), alt.Tooltip("Actual:Q", format=",.0f")]))
rule = alt.Chart(pd.DataFrame({"y": [m["busy_cut"]]})).mark_rule(color=ORANGE, strokeDash=[2, 3]).encode(y="y:Q")
layers.append(rule)
st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")
legend = f"Solid teal: {method} forecast · band: 80% range · orange dotted: busy threshold ({m['busy_cut']:.0f})"
st.caption(legend + (" · dashed: actual rentals" if show_actual else ""))

if show_actual:
    inside = ((frame.Actual >= frame.Low) & (frame.Actual <= frame.High)).mean()
    mae = (frame.Actual - frame.Forecast).abs().mean()
    st.write(f"On this day the {method.lower()} forecast missed by **{mae:,.0f} rentals per hour** on average, "
             f"and **{inside:.0%}** of hours landed inside the band.")

# ---- How much to trust it ------------------------------------------------
st.divider()
st.subheader("How much should a supervisor trust this?")
g, glo, ghi = m["gain"]
st.write(f"Across the whole test quarter the forest beat the weekly rule by **{g:.1f} rentals per hour**, "
         f"but the 95% interval runs from **{glo:+.1f} to {ghi:+.1f}**, so it may be no better at all. "
         "The weekly rule also won every cross-validation quarter and left fewer busy hours short. "
         "**Recommendation: schedule from the weekly rule, run the forest alongside, and switch only if it "
         "wins on new data without missing more peaks.**")

ci = m["ci"].rename(columns={0.025: "95% CI low", 0.975: "95% CI high"})
ci.insert(0, "CV MAE (4 quarters)", m["cv"][METHODS].mean())
ci["80% band coverage"] = m["cov"]["Coverage (target 0.80)"]
st.dataframe(ci.style.format({c: "{:.1f}" for c in ci.columns[:4]} | {"80% band coverage": "{:.0%}"}),
             width="stretch")
st.caption("MAE = mean absolute error in rentals per hour. Test intervals come from 3,000 paired 7-day block "
           "bootstrap resamples of Oct–Dec 2012. Bands are calibrated on cross-validation errors only; they "
           "cover slightly less than 80% on the test quarter because Thanksgiving weekend and the week of "
           "Christmas came in far below forecast; outside those holidays coverage is about 79%.")

with st.expander("When this forecast will fail"):
    st.markdown(
        "- **Holidays.** Last week was an ordinary week, so Thanksgiving and Christmas "
        "come in far below the band. Lower the slider for holiday weeks.\n"
        "- **Disrupted weeks.** Last week's count drives about 87% of the forest's splits. A storm, holiday or "
        "event last week carries straight into tomorrow's forecast unless you correct it with the slider.\n"
        "- **Missing history.** Hours with no count a week earlier fall back to a median and are flagged above.\n"
        "- **Old data.** The models learned 2011–2012 demand. The system is far larger now, so re-run the "
        "evaluation on recent trip data before using this for real shifts.\n"
        "- **Systemwide only.** It says when crews are needed, not which stations to visit.\n"
        "- **Weather is not used.** Tomorrow's observed weather is unknown at scheduling time.\n\n"
        "**What to monitor:** weekly MAE and the share of busy hours under-forecast, side by side for the "
        "weekly rule and the forest, plus how often actuals land outside the band.")

st.caption("Data: Hadi Fanaee-T, Bike Sharing Dataset, UCI Machine Learning Repository "
           "(doi.org/10.24432/C5W894). Forecasts are predictive, not causal. Code: "
           "github.com/xudavid715-cloud/Final-project")
