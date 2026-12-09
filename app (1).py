from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Capital Bikeshare | Shift planning", layout="centered")
st.caption("CAPITAL BIKESHARE   /   WASHINGTON, D.C.")
st.title("When are riders busiest?")
st.write("Compare hourly rental patterns before scheduling crews to move bikes.")

@st.cache_data
def hourly_profile():
    url = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
    with urlopen(url, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
        with archive.open("hour.csv") as file:
            data = pd.read_csv(file)
    history = data.loc[data.dteday < "2012-10-01"]
    return history.groupby(["hr", "workingday"]).cnt.mean().unstack().rename(
        columns={0: "Weekend or holiday", 1: "Workday"})

profile = hourly_profile()
choice = st.radio("Day type", ["Workday", "Weekend or holiday"], horizontal=True)
series = profile[choice]
left, right = st.columns(2)
left.metric("Peak hour", f"{series.idxmax():02d}:00")
right.metric("Average rentals at peak", f"{series.max():,.0f}")
st.line_chart(series, x_label="Local hour", y_label="Mean rentals per hour",
              color="#087C78", height=285)
st.caption("Historical averages  ·  January 2011 – September 2012  ·  UCI Bike Sharing")
