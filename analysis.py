# %% [markdown]
# # Statistical Analysis of Natural Disasters, Seasonal Patterns, and Crop Losses in Cambodia (1996–2016)
#
# **Course:** Statistical Data Analysis — CADT  |  **Lecturer:** Asst. Prof. Dr. PHAUK Sokkhey  |  **Tool:** Python
#
# **Dataset:** Disaster Loss and Damage Data for Cambodia (`di_report-cambodia.xls`) — UNDRR & NCDM (CamDi),
# via HDX: <https://data.humdata.org/dataset/disaster-loss-and-damage-data-for-cambodia>
#
# ### Research questions
# | RQ | Question | Lectures |
# |---|---|---|
# | **RQ1** | How do disaster duration and crop damage differ across hazard types? | L03, L04, L05 |
# | **RQ2** | How are disaster types linked to monsoon seasons, and what factors predict the number of victims? | L06, L07 |
# | **RQ3** | What is the seasonal trend of monthly disasters, and what is the 12-month forecast? | L03, L08 |
#
# ### Notebook map
# 0. Setup
# 1. Data cleaning (Checkpoint 1)
# 2. L01 — Descriptive statistics
# 3. L02 — Exploratory data analysis
# 4. L03 — Normality & probability models
# 5. L04 — Hypothesis tests & confidence intervals (RQ1)
# 6. L05 — One-way ANOVA / Kruskal–Wallis (RQ1)
# 7. L06 — Chi-square test of independence (RQ2)
# 8. L07 — Correlation & multiple regression (RQ2)
# 9. L08 — Time series decomposition & forecast (RQ3)
# 10. Summary of findings & limitations
#
# > Run all cells top-to-bottom (**Kernel → Restart & Run All**). Every table is saved to `tables/` and every figure to `figures/`
# > so they can be dropped straight into the report.

# %% [markdown]
# ## 0. Setup

# %%
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from IPython.display import display
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.proportion import (proportions_ztest, proportion_confint,
                                          confint_proportions_2indep)
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

# Windows terminals may not be UTF-8; make sure symbols like χ², λ and → can be printed
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# All paths are relative to the project folder, so the code works from any working directory
BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAW_FILE = BASE / "data" / "raw" / "di_report-cambodia.xls"
DATA_DIR, FIG_DIR, TAB_DIR = BASE / "data", BASE / "figures", BASE / "tables"
assert RAW_FILE.exists(), f"Raw data not found at {RAW_FILE} — open/run this from the project folder"
for d in (DATA_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(exist_ok=True)

ALPHA = 0.05
SEED = 42
# Count-based analyses (Poisson, time series) use only complete, consistently reported years — see §9.1
TS_START, TS_END = "2000-01-01", "2015-12-01"

# One fixed colour per hazard (colour follows the hazard in every chart)
HAZARD_ORDER = ["Flood", "Fire", "Storm", "Drought", "Lightning",
                "Pest Outbreak", "Epidemic", "River Bank Collapse"]
HAZARD_COLORS = dict(zip(HAZARD_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                        "#e87ba4", "#008300", "#6250d6", "#e34948"]))
TOP5 = HAZARD_ORDER[:5]
SEASON_COLORS = {"Wet (May–Oct)": "#2a78d6", "Dry (Nov–Apr)": "#eda100"}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": "#e6e6e3", "grid.linewidth": 0.8,
                     "axes.titleweight": "bold"})


def save_fig(fig, name):
    """Save a figure to figures/<name>.png."""
    fig.savefig(FIG_DIR / f"{name}.png")


def save_table(df, name, index=True):
    """Save a table to tables/<name>.csv and return it for display."""
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)
    return df


def p_fmt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def decision(p, alpha=ALPHA):
    return "Reject H0" if p < alpha else "Fail to reject H0"

# %% [markdown]
# ## 1. Data cleaning (Checkpoint 1)
#
# ### 1.1 Load the raw file

# %%
raw = pd.read_excel(RAW_FILE)  # needs the `xlrd` package for .xls
print(f"Raw shape: {raw.shape[0]:,} rows × {raw.shape[1]} columns")
raw.head()

# %% [markdown]
# ### 1.2 Remove exact duplicate rows

# %%
n_dup = raw.duplicated().sum()
df = raw.drop_duplicates().reset_index(drop=True)
print(f"Exact duplicates removed: {n_dup}  →  {len(df):,} unique records")

# %% [markdown]
# ### 1.3 Data-quality profile and empty columns
# `Losses $Local`, `Losses $USD` and `Missing` are (almost) always 0 and `Location` is almost always empty, so they carry no
# information and are dropped. This is reported as a limitation: **the dataset has no monetary loss information.**

# %%
quality = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "% missing": raw.isna().mean() * 100,
    "% zeros": (raw == 0).mean() * 100,
    "n unique": raw.nunique(),
})
save_table(quality.round(2), "t01_raw_quality_profile")

# %%
DROP_COLS = ["Losses $Local", "Losses $USD", "Missing", "Location"]
df = df.drop(columns=DROP_COLS)

df = df.rename(columns={
    "Serial": "serial", "Event": "event", "Code Province": "prov_code",
    "Code District": "dist_code", "Code Commune": "comm_code", "Date (YMD)": "date_raw",
    "Duration (d)": "duration_raw", "Source": "source", "Deaths": "deaths",
    "Injured": "injured", "Houses Destroyed": "houses_destroyed",
    "Houses Damaged": "houses_damaged", "Victims": "victims", "Affected": "affected",
    "Relocated": "relocated", "Evacuated": "evacuated",
    "Education centers": "edu_centers", "Hospitals": "hospitals",
    "Damages in crops Ha.": "crops_ha", "Lost Cattle": "lost_cattle",
    "Damages in roads Mts": "roads_m",
})
print("Dropped:", DROP_COLS)
print("Remaining columns:", df.columns.tolist())

# %% [markdown]
# ### 1.4 Fix malformed dates
# Dates are stored as text `Y/M/D`. By the DesInventar convention, `2011/9/0` means *September 2011, day unknown*, and
# `2004/0/0` means *2004, month unknown*. We split the string, treat day = 0 and month = 0 as unknown, and build a
# **Year–Month** variable for the seasonal and monthly analyses.

# %%
parts = df["date_raw"].astype(str).str.split("/", expand=True).astype(int)
df["year"] = parts[0]
df["month"] = parts[1].replace(0, np.nan).astype("Int64")
df["day"] = parts[2].replace(0, np.nan).astype("Int64")
df["year_month"] = pd.to_datetime(
    dict(year=df["year"], month=df["month"].fillna(1).astype(int), day=1))
df.loc[df["month"].isna(), "year_month"] = pd.NaT

print(f"Day unknown (day = 0):     {df['day'].isna().sum():,} rows")
print(f"Month unknown (month = 0): {df['month'].isna().sum():,} rows (kept for yearly counts, "
      "excluded from monthly/seasonal analysis)")
print(f"Date range: {df['year_month'].min():%Y-%m} to {df['year_month'].max():%Y-%m}")

# %% [markdown]
# ### 1.5 Province names, administrative level and monsoon season
# * `prov_code` 01–24 follows the pre-2013 boundaries (Tbong Khmum, code 25, did not exist yet).
# * Each record is reported at **province**, **district** or **commune** level (empty lower-level codes).
# * Season: **Wet = May–October**, **Dry = November–April**.

# %%
PROVINCES = {
    1: "Banteay Meanchey", 2: "Battambang", 3: "Kampong Cham", 4: "Kampong Chhnang",
    5: "Kampong Speu", 6: "Kampong Thom", 7: "Kampot", 8: "Kandal", 9: "Koh Kong",
    10: "Kratie", 11: "Mondulkiri", 12: "Phnom Penh", 13: "Preah Vihear", 14: "Prey Veng",
    15: "Pursat", 16: "Ratanakiri", 17: "Siem Reap", 18: "Preah Sihanouk", 19: "Stung Treng",
    20: "Svay Rieng", 21: "Takeo", 22: "Oddar Meanchey", 23: "Kep", 24: "Pailin",
}
df["province"] = df["prov_code"].map(PROVINCES)
assert df["province"].notna().all(), "unmapped province code"

df["admin_level"] = np.select(
    [df["dist_code"].isna(), df["comm_code"].isna()], ["Province", "District"], "Commune")

df["season"] = np.where(df["month"].between(5, 10).fillna(False), "Wet (May–Oct)", "Dry (Nov–Apr)")
df.loc[df["month"].isna(), "season"] = None
df["event"] = pd.Categorical(df["event"], categories=HAZARD_ORDER, ordered=True)

print(df["admin_level"].value_counts().to_string())

# %% [markdown]
# ### 1.6 Duration: 0 means *not recorded*
# 53% of records have `Duration = 0`, and for some hazards almost all of them (pest outbreaks 98%). A disaster cannot last
# zero days, so 0 is a **missing value code**, not a real duration. Keeping them would pull every duration average towards
# zero and bias the RQ1 comparisons. We keep the raw column and create `duration_d` with 0 → missing.

# %%
df["duration_d"] = df["duration_raw"].replace(0, np.nan)
dur_missing = (df.groupby("event", observed=True)["duration_d"]
                 .apply(lambda s: s.isna().mean() * 100).rename("% duration not recorded"))
dur_missing.round(1).to_frame()

# %% [markdown]
# ### 1.7 Implausible crop-damage values
# Three commune/district records for the September 2009 flood in **Ratanakiri** report 1,132,241 ha, 676,457 ha and
# 539,477 ha of crops damaged. Ratanakiri's *entire* land area is about 1.08 million ha, so these values are impossible
# (most likely a unit/typing error). Records above 500,000 ha are set to missing for crop damage and flagged.

# %%
CROP_MAX_PLAUSIBLE = 500_000
df["crops_flag_implausible"] = df["crops_ha"] > CROP_MAX_PLAUSIBLE
display(df.loc[df["crops_flag_implausible"],
               ["serial", "event", "province", "admin_level", "date_raw", "crops_ha", "victims"]])
df.loc[df["crops_flag_implausible"], "crops_ha"] = np.nan

# %% [markdown]
# ### 1.8 From records to *disaster occurrences* (unit of analysis)
# **Important:** one row is **not** one disaster. The data is reported at commune/district/province level, so one big event is
# split into many rows — e.g. the 2013 flood has 874 rows and the 2011 flood about 770. In addition, some events have both a
# province-level total row *and* district/commune rows, so adding all rows would double-count.
#
# For the inferential analysis we therefore use a **disaster occurrence** = one hazard type hitting one province in one month
# (`event × province × year-month`). For each occurrence:
# * impact variables (victims, crops, houses, …) are summed **within each admin level**, and the **largest level total** is
#   kept — this avoids double-counting a province total together with its commune rows;
# * duration = the longest recorded duration (missing if none recorded);
# * `n_records` keeps how many rows were merged.
#
# Record-level data is still used for the descriptive statistics in L01/L02.

# %%
IMPACT = ["deaths", "injured", "houses_destroyed", "houses_damaged", "victims", "affected",
          "relocated", "evacuated", "edu_centers", "hospitals", "crops_ha", "lost_cattle", "roads_m"]
KEYS = ["event", "province", "year_month"]

dm = df.dropna(subset=["year_month"])
level_sums = dm.groupby(KEYS + ["admin_level"], observed=True)[IMPACT].sum(min_count=1)
occ = level_sums.groupby(level=KEYS, observed=True).max()
extra = dm.groupby(KEYS, observed=True).agg(
    duration_d=("duration_d", "max"),
    n_records=("serial", "size"),
    season=("season", "first"),
    prov_code=("prov_code", "first"),
)
occ = occ.join(extra).reset_index()
occ["event"] = pd.Categorical(occ["event"], categories=HAZARD_ORDER, ordered=True)
occ["year"] = occ["year_month"].dt.year
occ["month"] = occ["year_month"].dt.month
occ["any_crop_damage"] = (occ["crops_ha"] > 0).astype(int)
occ["any_death"] = (occ["deaths"] > 0).astype(int)
for c in ["victims", "crops_ha", "duration_d", "houses_destroyed", "houses_damaged",
          "evacuated", "deaths", "injured", "roads_m", "lost_cattle"]:
    occ[f"log_{c}"] = np.log1p(occ[c])

print(f"{len(dm):,} dated records  →  {len(occ):,} disaster occurrences "
      f"(median {occ['n_records'].median():.0f} records per occurrence, max {occ['n_records'].max()})")
occ.head()

# %% [markdown]
# ### 1.9 Save the cleaned datasets

# %%
df.to_csv(DATA_DIR / "cambodia_disasters_clean_records.csv", index=False)
occ.to_csv(DATA_DIR / "cambodia_disaster_occurrences.csv", index=False)

cleaning_log = pd.DataFrame([
    ("Raw records", len(raw)),
    ("Exact duplicates removed", n_dup),
    ("Clean records", len(df)),
    ("Columns dropped (empty)", len(DROP_COLS)),
    ("Records with unknown day", int(df["day"].isna().sum())),
    ("Records with unknown month (excluded from monthly analysis)", int(df["month"].isna().sum())),
    ("Records with duration not recorded (0 → missing)", int(df["duration_d"].isna().sum())),
    ("Implausible crop values set to missing", int(df["crops_flag_implausible"].sum())),
    ("Disaster occurrences (event × province × month)", len(occ)),
], columns=["Step", "Count"])
save_table(cleaning_log, "t02_cleaning_log", index=False)

# %% [markdown]
# ## 2. L01 — Descriptive statistics
#
# ### 2.1 Frequency tables

# %%
freq_event = pd.DataFrame({"Records": df["event"].value_counts(),
                           "Occurrences": occ["event"].value_counts()}).loc[HAZARD_ORDER]
freq_event["% records"] = freq_event["Records"] / freq_event["Records"].sum() * 100
freq_event["% occurrences"] = freq_event["Occurrences"] / freq_event["Occurrences"].sum() * 100
save_table(freq_event.round(1), "t03_frequency_hazard")

# %%
freq_season = pd.crosstab(occ["event"], occ["season"], margins=True, margins_name="Total")
freq_prov = (df["province"].value_counts().rename("Records").to_frame()
             .assign(**{"%": lambda t: t["Records"] / t["Records"].sum() * 100}))
display(freq_season)
save_table(freq_prov.round(1), "t04_frequency_province").head(10)

# %% [markdown]
# ### 2.2 Summary statistics of the impact variables (record level)
# The median of almost every impact variable is **0** while the mean is large — a sign of extreme right skew.
# Medians and IQRs describe a "typical" disaster better than means here.

# %%
def describe_numeric(data, cols):
    rows = {}
    for c in cols:
        s = data[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        rows[c] = {"n": len(s), "Mean": s.mean(), "SD": s.std(), "Min": s.min(), "Q1": q1,
                   "Median": s.median(), "Q3": q3, "Max": s.max(), "Skewness": s.skew(),
                   "% zeros": (s == 0).mean() * 100}
    return pd.DataFrame(rows).T


NUM_COLS = ["duration_d", "victims", "crops_ha", "deaths", "injured", "houses_destroyed",
            "houses_damaged", "evacuated", "roads_m", "lost_cattle"]
desc_records = describe_numeric(df, NUM_COLS)
save_table(desc_records.round(2), "t05_descriptive_records")

# %% [markdown]
# ### 2.3 Grouped by hazard type and by season (occurrence level)

# %%
by_hazard = occ.groupby("event", observed=True).agg(
    occurrences=("event", "size"),
    duration_n=("duration_d", "count"),
    duration_median=("duration_d", "median"),
    duration_mean=("duration_d", "mean"),
    crops_median=("crops_ha", "median"),
    crops_mean=("crops_ha", "mean"),
    crops_total=("crops_ha", "sum"),
    pct_with_crop_damage=("any_crop_damage", "mean"),
    victims_median=("victims", "median"),
    victims_total=("victims", "sum"),
    deaths_total=("deaths", "sum"),
)
by_hazard["pct_with_crop_damage"] *= 100
save_table(by_hazard.round(1), "t06_descriptive_by_hazard")

# %%
by_season = occ.groupby("season").agg(
    occurrences=("event", "size"),
    duration_median=("duration_d", "median"),
    crops_mean=("crops_ha", "mean"),
    crops_total=("crops_ha", "sum"),
    pct_with_crop_damage=("any_crop_damage", "mean"),
    victims_total=("victims", "sum"),
    deaths_total=("deaths", "sum"),
)
by_season["pct_with_crop_damage"] *= 100
save_table(by_season.round(1), "t07_descriptive_by_season")

# %% [markdown]
# ## 3. L02 — Exploratory data analysis
#
# ### 3.1 IQR outlier check
# Because Q1 = Q3 = 0 for most impact variables, the IQR rule flags *every* non-zero value as an outlier. We therefore apply
# the IQR rule on the log1p scale among non-zero values. Outliers are **kept** — big disasters are real and are exactly what
# we want to study; the log transform and non-parametric tests limit their influence.

# %%
def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()


out_rows = {}
for c in NUM_COLS:
    s = df[c].dropna()
    nz = np.log1p(s[s > 0])
    out_rows[c] = {"IQR outliers (raw scale)": iqr_outliers(s),
                   "% raw": iqr_outliers(s) / len(s) * 100,
                   "non-zero n": len(nz),
                   "IQR outliers (log1p, non-zero)": iqr_outliers(nz) if len(nz) else 0}
save_table(pd.DataFrame(out_rows).T.round(1), "t08_iqr_outliers")

# %% [markdown]
# ### 3.2 Hazard frequency

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
counts = occ["event"].value_counts().reindex(HAZARD_ORDER)
ax.barh(counts.index[::-1], counts.values[::-1],
        color=[HAZARD_COLORS[h] for h in counts.index[::-1]], height=0.65)
for y, v in enumerate(counts.values[::-1]):
    ax.text(v + 10, y, f"{v:,} ({v / counts.sum():.0%})", va="center", fontsize=9, color="#52514e")
ax.set(title="Disaster occurrences by hazard type, Cambodia 1996–2016",
       xlabel="Occurrences (hazard × province × month)", ylabel="")
ax.grid(axis="y", visible=False)
save_fig(fig, "f01_hazard_frequency")
plt.show()

# %% [markdown]
# ### 3.3 Records per year — reporting changes over time

# %%
yearly = (df.groupby(["year", "event"], observed=True).size().unstack(fill_value=0)
            .reindex(columns=HAZARD_ORDER, fill_value=0))
fig, ax = plt.subplots(figsize=(10, 4.5))
bottom = np.zeros(len(yearly))
for h in HAZARD_ORDER:
    ax.bar(yearly.index, yearly[h], bottom=bottom, color=HAZARD_COLORS[h], label=h,
           width=0.8, edgecolor="white", linewidth=0.8)
    bottom += yearly[h].values
ax.set(title="Number of disaster records per year by hazard", xlabel="Year", ylabel="Records")
ax.set_xticks(yearly.index)
ax.tick_params(axis="x", rotation=45)
ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper left")
ax.grid(axis="x", visible=False)
save_fig(fig, "f02_records_per_year")
plt.show()

# %% [markdown]
# ### 3.4 When does each hazard happen? (month × hazard)

# %%
mh = (occ.groupby(["event", "month"], observed=True).size().unstack(fill_value=0)
         .reindex(columns=range(1, 13), fill_value=0))
mh_pct = mh.div(mh.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(10, 4.2))
sns.heatmap(mh_pct, cmap="Blues", annot=True, fmt=".0f", cbar_kws={"label": "% of hazard's occurrences"},
            linewidths=1, linecolor="white", ax=ax)
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set(title="Share of each hazard's occurrences by month (dashed lines = wet season, May–Oct)",
       xlabel="", ylabel="")
ax.axvline(4, color="#52514e", lw=1.2, ls="--")
ax.axvline(10, color="#52514e", lw=1.2, ls="--")
save_fig(fig, "f03_month_hazard_heatmap")
plt.show()

# %% [markdown]
# ### 3.5 Distributions: raw vs log1p scale

# %%
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for j, (c, lab) in enumerate([("victims", "Victims"), ("crops_ha", "Crop damage (ha)"),
                              ("duration_d", "Duration (days)")]):
    s = occ[c].dropna()
    axes[0, j].hist(s, bins=40, color="#2a78d6", edgecolor="white")
    axes[0, j].set(title=f"{lab} — raw (skew = {s.skew():.1f})", ylabel="Occurrences")
    axes[1, j].hist(np.log1p(s), bins=40, color="#1baf7a", edgecolor="white")
    axes[1, j].set(title=f"log1p({lab}) (skew = {np.log1p(s).skew():.1f})", ylabel="Occurrences")
fig.suptitle("Impact variables are extremely right-skewed; log1p makes them usable", fontweight="bold")
fig.tight_layout()
save_fig(fig, "f04_histograms_raw_vs_log")
plt.show()

# %% [markdown]
# ### 3.6 Box plots by hazard type (log scale)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (c, lab) in zip(axes, [("log_crops_ha", "log1p(crop damage, ha)"),
                               ("log_duration_d", "log1p(duration, days)")]):
    sns.boxplot(data=occ, x="event", y=c, order=HAZARD_ORDER, hue="event", hue_order=HAZARD_ORDER, palette=HAZARD_COLORS, legend=False, dodge=False,
                ax=ax, fliersize=2, linewidth=1)
    ax.set(xlabel="", ylabel=lab, title=lab + " by hazard")
    ax.tick_params(axis="x", rotation=40)
fig.tight_layout()
save_fig(fig, "f05_boxplots_by_hazard")
plt.show()

# %% [markdown]
# ### 3.7 Scatter plot and correlation heatmap

# %%
fig, ax = plt.subplots(figsize=(6.5, 5))
for h in TOP5:
    sub = occ[occ["event"] == h]
    ax.scatter(sub["log_crops_ha"], sub["log_victims"], s=12, alpha=0.55,
               color=HAZARD_COLORS[h], label=h, edgecolor="white", linewidth=0.3)
ax.set(xlabel="log1p(crop damage, ha)", ylabel="log1p(victims)",
       title="Crop damage vs. victims (top 5 hazards)")
ax.legend(frameon=False, fontsize=8)
save_fig(fig, "f06_scatter_crops_victims")
plt.show()

# %%
CORR_COLS = ["log_victims", "log_crops_ha", "log_houses_destroyed", "log_houses_damaged",
             "log_evacuated", "log_deaths", "log_injured", "log_roads_m", "log_lost_cattle",
             "log_duration_d"]
corr = occ[CORR_COLS].corr(method="pearson")
fig, ax = plt.subplots(figsize=(8.5, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True,
            linewidths=1, linecolor="white", cbar_kws={"shrink": 0.7},
            xticklabels=[c.replace("log_", "") for c in CORR_COLS],
            yticklabels=[c.replace("log_", "") for c in CORR_COLS], ax=ax)
ax.set_title("Pearson correlation of log1p-transformed impacts")
save_fig(fig, "f07_correlation_heatmap")
plt.show()

# %% [markdown]
# ## 4. L03 — Normality & probability models
#
# ### 4.1 Q–Q plots and Shapiro–Wilk tests
# H0: the data come from a normal distribution. With n in the hundreds Shapiro–Wilk rejects even small departures, so we read
# the Q–Q plots together with the p-values.

# %%
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
norm_rows = []
for j, (c, lab) in enumerate([("victims", "Victims"), ("crops_ha", "Crop damage"),
                              ("duration_d", "Duration")]):
    s = occ[c].dropna()
    s = s[s > 0]  # positive values only, so the log is meaningful
    for i, (vals, scale) in enumerate([(s, "raw"), (np.log(s), "log")]):
        stats.probplot(vals, dist="norm", plot=axes[i, j])
        axes[i, j].set_title(f"{lab} ({scale}, >0), n = {len(vals)}")
        axes[i, j].get_lines()[0].set(markersize=3, markerfacecolor="#2a78d6", markeredgecolor="#2a78d6")
        axes[i, j].get_lines()[1].set(color="#e34948")
        w, p = stats.shapiro(vals)
        norm_rows.append({"Variable": lab, "Scale": scale, "n": len(vals), "W": w, "p-value": p,
                          "Skewness": stats.skew(vals), "Decision": decision(p)})
fig.tight_layout()
save_fig(fig, "f08_qq_plots")
plt.show()
save_table(pd.DataFrame(norm_rows).round(4), "t09_shapiro_overall", index=False)

# %% [markdown]
# ### 4.2 Poisson model for the monthly number of flood occurrences
# Let *X* = number of provinces hit by a flood in a month. A Poisson model assumes events happen independently at a
# constant rate λ, so mean = variance. Floods are strongly seasonal, so we fit the model to **wet-season months
# (May–Oct), 2000–2015** (complete years with consistent reporting — see §9.1).

# %%
MONTH_INDEX = pd.date_range("1996-01-01", occ["year_month"].max(), freq="MS")
flood_monthly = (occ[occ["event"] == "Flood"].groupby("year_month").size()
                   .reindex(MONTH_INDEX, fill_value=0))
fm = flood_monthly[TS_START:TS_END]
fm = fm[fm.index.month.isin(range(5, 11))]

lam = fm.mean()
var = fm.var()
print(f"Wet-season months: n = {len(fm)},  mean λ = {lam:.2f},  variance = {var:.2f},  "
      f"dispersion index (var/mean) = {var / lam:.2f}")

# Observed vs Poisson-expected frequencies, with a chi-square goodness-of-fit test
K = 8  # last bin = "8 or more"
obs = np.array([(fm == k).sum() for k in range(K)] + [(fm >= K).sum()])
probs = np.array([stats.poisson.pmf(k, lam) for k in range(K)] + [stats.poisson.sf(K - 1, lam)])
exp = probs * len(fm)
gof = pd.DataFrame({"k": [str(k) for k in range(K)] + [f"{K}+"], "Observed": obs,
                    "Poisson expected": exp})
chi2_gof, p_gof = stats.chisquare(obs, exp, ddof=1)  # 1 parameter (λ) estimated
print(f"Chi-square goodness of fit: χ² = {chi2_gof:.1f}, p = {p_gof:.4g} → {decision(p_gof)}")
display(gof.round(2))

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(K + 1)
ax.bar(x - 0.2, obs, width=0.4, color="#2a78d6", label="Observed")
ax.bar(x + 0.2, exp, width=0.4, color="#eda100", label=f"Poisson(λ = {lam:.2f})")
ax.set_xticks(x, gof["k"])
ax.set(xlabel="Flood occurrences in a wet-season month", ylabel="Number of months",
       title="Monthly flood counts vs. Poisson model (wet season, 2000–2015)")
ax.legend(frameon=False)
ax.grid(axis="x", visible=False)
save_fig(fig, "f09_poisson_floods")
plt.show()

poisson_probs = pd.DataFrame({
    "Event": ["P(X = 0)", "P(X ≥ 1)", "P(X ≥ 5)", "P(X ≥ 10)"],
    "Poisson model": [stats.poisson.pmf(0, lam), stats.poisson.sf(0, lam),
                      stats.poisson.sf(4, lam), stats.poisson.sf(9, lam)],
    "Observed share": [(fm == 0).mean(), (fm >= 1).mean(), (fm >= 5).mean(), (fm >= 10).mean()],
})
save_table(poisson_probs.round(3), "t10_poisson_probabilities", index=False)

# %% [markdown]
# ### 4.3 Binomial model for crop-damage risk
# Let *p* = probability that a flood occurrence damages crops. For the next *n* = 10 flood occurrences,
# *Y* ~ Binomial(10, p) is the number that will damage crops.

# %%
floods = occ[occ["event"] == "Flood"]
n_fl, k_fl = len(floods), int(floods["any_crop_damage"].sum())
p_hat = k_fl / n_fl
ci_lo, ci_hi = proportion_confint(k_fl, n_fl, alpha=ALPHA, method="wilson")
print(f"Flood occurrences damaging crops: {k_fl}/{n_fl} = {p_hat:.3f}  (95% Wilson CI {ci_lo:.3f}–{ci_hi:.3f})")

n_next = 10
binom_tab = pd.DataFrame({"y": np.arange(n_next + 1),
                          "P(Y = y)": stats.binom.pmf(np.arange(n_next + 1), n_next, p_hat),
                          "P(Y ≥ y)": stats.binom.sf(np.arange(n_next + 1) - 1, n_next, p_hat)})
print(f"P(at least 5 of the next 10 floods damage crops) = {stats.binom.sf(4, n_next, p_hat):.3f}")
print(f"P(all 10 damage crops) = {stats.binom.pmf(10, n_next, p_hat):.4f}")
print(f"Expected number = n·p = {n_next * p_hat:.2f}, SD = {np.sqrt(n_next * p_hat * (1 - p_hat)):.2f}")
save_table(binom_tab.round(4), "t11_binomial_crop_risk", index=False)

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(binom_tab["y"], binom_tab["P(Y = y)"], color="#2a78d6", width=0.65)
ax.set(xlabel="Number of the next 10 flood occurrences that damage crops", ylabel="Probability",
       title=f"Binomial(n = 10, p = {p_hat:.2f}) model of flood crop-damage risk")
ax.set_xticks(range(n_next + 1))
ax.grid(axis="x", visible=False)
save_fig(fig, "f10_binomial_crop_risk")
plt.show()

# %% [markdown]
# ## 5. L04 — Hypothesis tests & confidence intervals (RQ1)
#
# ### 5.1 Do floods and droughts last equally long?
# * **H0:** mean log-duration of floods = mean log-duration of droughts  **H1:** they differ (two-sided, α = 0.05)
# * Only occurrences with a recorded duration are used. Duration is tested on the log scale (it is right-skewed), so the
#   difference back-transforms to a **ratio of geometric means**.
# * **Welch t-test** (no equal-variance assumption) + **Mann–Whitney U** (non-parametric check, compares distributions/medians).

# %%
dur_fl = occ.loc[(occ["event"] == "Flood"), "duration_d"].dropna()
dur_dr = occ.loc[(occ["event"] == "Drought"), "duration_d"].dropna()
a, b = np.log(dur_fl), np.log(dur_dr)

t_res = stats.ttest_ind(a, b, equal_var=False)
ci = t_res.confidence_interval(confidence_level=1 - ALPHA)
sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
cohen_d = (a.mean() - b.mean()) / sp

mw = stats.mannwhitneyu(dur_fl, dur_dr, alternative="two-sided")
rank_biserial = 1 - 2 * mw.statistic / (len(dur_fl) * len(dur_dr))


def mean_ci(x):
    m, se = x.mean(), stats.sem(x)
    h = se * stats.t.ppf(1 - ALPHA / 2, len(x) - 1)
    return m, m - h, m + h


gm = pd.DataFrame([[name, len(x), np.median(np.exp(x)), *np.exp(mean_ci(x))]
                   for name, x in [("Flood", a), ("Drought", b)]],
                  columns=["Hazard", "n", "Median (days)", "Geometric mean (days)", "95% CI low", "95% CI high"])
display(gm.round(2))

test_dur = pd.DataFrame([
    {"Test": "Welch t-test on log(duration)", "Statistic": t_res.statistic, "df": t_res.df,
     "p-value": t_res.pvalue, "Effect size": f"Cohen's d = {cohen_d:.2f}",
     "95% CI": f"ratio of geometric means {np.exp(ci.low):.2f}–{np.exp(ci.high):.2f} "
               f"(point {np.exp(a.mean() - b.mean()):.2f})",
     "Decision": decision(t_res.pvalue)},
    {"Test": "Mann–Whitney U", "Statistic": mw.statistic, "df": np.nan, "p-value": mw.pvalue,
     "Effect size": f"rank-biserial r = {rank_biserial:.2f}", "95% CI": "",
     "Decision": decision(mw.pvalue)},
])
save_table(test_dur, "t12_flood_vs_drought_duration", index=False)

# %% [markdown]
# ### 5.2 Do floods damage crops more often than droughts and storms? (two-proportion z-test)
# * **H0:** p(crop damage | Flood) = p(crop damage | Drought) — and separately vs. Storm.  **H1:** they differ.

# %%
prop_rows = []
for other in ["Drought", "Storm"]:
    g1, g2 = occ[occ["event"] == "Flood"], occ[occ["event"] == other]
    c1, n1 = int(g1["any_crop_damage"].sum()), len(g1)
    c2, n2 = int(g2["any_crop_damage"].sum()), len(g2)
    z, p = proportions_ztest([c1, c2], [n1, n2])
    lo, hi = confint_proportions_2indep(c1, n1, c2, n2, method="wald", compare="diff", alpha=ALPHA)
    prop_rows.append({"Comparison": f"Flood vs {other}", "Flood %": c1 / n1 * 100,
                      f"Other %": c2 / n2 * 100, "Difference (pp)": (c1 / n1 - c2 / n2) * 100,
                      "95% CI (pp)": f"{lo * 100:.1f} to {hi * 100:.1f}",
                      "z": z, "p-value": p, "Decision": decision(p)})
save_table(pd.DataFrame(prop_rows).round(3), "t13_two_proportion_ztest", index=False)

# %% [markdown]
# ## 6. L05 — One-way ANOVA / Kruskal–Wallis (RQ1)
# We compare the **five most common hazards** (Flood, Fire, Storm, Drought, Lightning; the other three have too few
# occurrences). Steps for each outcome: assumption checks (Levene for equal variances, Shapiro–Wilk on residuals) →
# classic one-way ANOVA → **Welch ANOVA** (robust to unequal variances) → **Kruskal–Wallis** (non-parametric) →
# **Tukey HSD** post-hoc.

# %%
def oneway_suite(data, y, label):
    d = data[data["event"].isin(TOP5)].dropna(subset=[y]).copy()
    d["event"] = d["event"].cat.remove_unused_categories()
    groups = [g[y].values for _, g in d.groupby("event", observed=True)]

    lev = stats.levene(*groups, center="median")
    model = smf.ols(f"{y} ~ C(event)", data=d).fit()
    resid = model.resid.sample(min(5000, len(d)), random_state=SEED)
    shp = stats.shapiro(resid)
    aov = sm.stats.anova_lm(model, typ=2)
    eta2 = aov.loc["C(event)", "sum_sq"] / aov["sum_sq"].sum()
    welch = anova_oneway(d[y], d["event"], use_var="unequal", welch_correction=True)
    kw = stats.kruskal(*groups)
    eps2 = (kw.statistic - len(groups) + 1) / (len(d) - len(groups))

    summary = pd.DataFrame([
        ("Levene (equal variances)", lev.statistic, np.nan, lev.pvalue, ""),
        ("Shapiro–Wilk on residuals", shp.statistic, np.nan, shp.pvalue, ""),
        ("One-way ANOVA", aov.loc["C(event)", "F"], aov.loc["C(event)", "df"],
         aov.loc["C(event)", "PR(>F)"], f"η² = {eta2:.3f}"),
        ("Welch ANOVA", welch.statistic, welch.df[1], welch.pvalue, ""),
        ("Kruskal–Wallis", kw.statistic, len(groups) - 1, kw.pvalue, f"ε² = {eps2:.3f}"),
    ], columns=["Test", "Statistic", "df", "p-value", "Effect size"])
    summary["Decision"] = summary["p-value"].map(decision)
    summary.insert(0, "Outcome", label)

    tk = pairwise_tukeyhsd(d[y], d["event"].astype(str), alpha=ALPHA)
    tukey = pd.DataFrame(tk._results_table.data[1:], columns=tk._results_table.data[0])
    n_per = d.groupby("event", observed=True)[y].agg(["count", "mean", "median"])
    return summary, tukey, n_per


aov_crop, tukey_crop, n_crop = oneway_suite(occ, "log_crops_ha", "log1p(crop damage)")
display(n_crop.round(3))
display(save_table(aov_crop, "t14_anova_crops", index=False))
save_table(tukey_crop, "t15_tukey_crops", index=False)

# %%
aov_dur, tukey_dur, n_dur = oneway_suite(occ, "log_duration_d", "log1p(duration)")
display(n_dur.round(3))
display(save_table(aov_dur, "t16_anova_duration", index=False))
save_table(tukey_dur, "t17_tukey_duration", index=False)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, (y, lab) in zip(axes, [("log_crops_ha", "log1p(crop damage, ha)"),
                               ("log_duration_d", "log1p(duration, days)")]):
    d = occ[occ["event"].isin(TOP5)].dropna(subset=[y])
    m = d.groupby("event", observed=True)[y].agg(["mean", "sem", "count"]).reindex(TOP5)
    h = m["sem"] * stats.t.ppf(0.975, m["count"] - 1)
    ax.errorbar(range(len(TOP5)), m["mean"], yerr=h, fmt="none", ecolor="#52514e", capsize=4, lw=1.5)
    ax.scatter(range(len(TOP5)), m["mean"], s=70, color=[HAZARD_COLORS[t] for t in TOP5], zorder=3)
    ax.set_xticks(range(len(TOP5)), TOP5)
    ax.set(title=f"Mean {lab} with 95% CI", ylabel=lab)
fig.tight_layout()
save_fig(fig, "f11_anova_means_ci")
plt.show()

# %% [markdown]
# ### 6.1 Bonus — Two-way ANOVA: hazard × season on crop damage
# Does the effect of hazard type on crop damage depend on the season?

# %%
d2 = occ[occ["event"].isin(TOP5)].dropna(subset=["log_crops_ha"]).copy()
d2["event"] = d2["event"].cat.remove_unused_categories()
m2 = smf.ols("log_crops_ha ~ C(event) * C(season)", data=d2).fit()
aov2 = sm.stats.anova_lm(m2, typ=2)
aov2["partial η²"] = aov2["sum_sq"] / (aov2["sum_sq"] + aov2.loc["Residual", "sum_sq"])
aov2.loc["Residual", "partial η²"] = np.nan
save_table(aov2.round(4), "t18_two_way_anova")

# %%
fig, ax = plt.subplots(figsize=(7, 4))
im = d2.groupby(["event", "season"], observed=True)["log_crops_ha"].mean().unstack()
for s, col in SEASON_COLORS.items():
    ax.plot(TOP5, im.loc[TOP5, s], marker="o", lw=2, color=col, label=s)
ax.set(title="Interaction plot: mean log1p(crop damage)", ylabel="Mean log1p(crop damage, ha)")
ax.legend(frameon=False)
save_fig(fig, "f12_interaction_plot")
plt.show()

# %% [markdown]
# ## 7. L06 — Chi-square test of independence: hazard type × monsoon season (RQ2)
# * **H0:** hazard type and season are independent (each hazard is equally likely in wet and dry season).
# * **H1:** hazard type and season are associated.

# %%
ct = pd.crosstab(occ.loc[occ["event"].isin(TOP5), "event"].cat.remove_unused_categories(),
                 occ.loc[occ["event"].isin(TOP5), "season"])
chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
n_ct = ct.values.sum()
cramers_v = np.sqrt(chi2 / (n_ct * (min(ct.shape) - 1)))
expected = pd.DataFrame(expected, index=ct.index, columns=ct.columns)
std_resid = (ct - expected) / np.sqrt(expected)

print("Observed counts:"); display(ct)
print("Expected counts (all must be ≥ 5):"); display(expected.round(1))
print(f"Minimum expected count = {expected.values.min():.1f}  → assumption {'met' if expected.values.min() >= 5 else 'NOT met'}")
chi_tab = pd.DataFrame([{"χ²": chi2, "df": dof, "p-value": p_chi, "n": n_ct,
                         "Cramér's V": cramers_v, "Decision": decision(p_chi)}])
save_table(chi_tab.round(4), "t19_chi_square", index=False)
save_table(pd.concat({"observed": ct, "expected": expected.round(1),
                      "std_residual": std_resid.round(2)}, axis=1), "t20_chi_square_tables")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
share = ct.div(ct.sum(axis=1), axis=0) * 100
left = np.zeros(len(share))
for s, col in SEASON_COLORS.items():
    axes[0].barh(share.index[::-1], share[s][::-1], left=left, color=col, label=s,
                 edgecolor="white", linewidth=2, height=0.65)
    left += share[s][::-1].values
axes[0].axvline(50, color="#52514e", lw=1, ls="--")
axes[0].set(xlabel="% of occurrences")
axes[0].set_title("Season split by hazard type", pad=30)
axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, fontsize=9)
axes[0].grid(axis="y", visible=False)
sns.heatmap(std_resid, annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=axes[1],
            linewidths=1, linecolor="white", cbar_kws={"label": "standardised residual"})
axes[1].set(title="Standardised residuals (|r| > 2 = notable)", xlabel="", ylabel="")
axes[1].tick_params(axis="y", rotation=0)
fig.tight_layout()
save_fig(fig, "f13_chi_square_season")
plt.show()

# %% [markdown]
# ## 8. L07 — Correlation & multiple regression: what predicts the number of victims? (RQ2)
#
# ### 8.1 Pearson and Spearman correlations with log1p(victims)
# Pearson is computed on log1p values (linear relationship); Spearman on raw values (monotonic relationship, robust to skew).

# %%
PRED_RAW = ["crops_ha", "houses_destroyed", "houses_damaged", "evacuated", "deaths",
            "injured", "roads_m", "lost_cattle", "duration_d"]
corr_rows = []
for c in PRED_RAW:
    d = occ[["victims", c]].dropna()
    r, pr = stats.pearsonr(np.log1p(d["victims"]), np.log1p(d[c]))
    rho, ps = stats.spearmanr(d["victims"], d[c])
    corr_rows.append({"Variable": c, "n": len(d), "Pearson r (log1p)": r, "p (Pearson)": pr,
                      "Spearman ρ": rho, "p (Spearman)": ps})
corr_tab = pd.DataFrame(corr_rows).sort_values("Spearman ρ", ascending=False)
save_table(corr_tab.round(4), "t21_correlations_victims", index=False)

# %% [markdown]
# ### 8.2 Multiple linear regression on log1p(victims)
# * **Model 1:** numerical predictors only (all log1p-transformed).
# * **Model 2:** Model 1 + hazard type + season (dummy variables; reference = Flood, Dry season).
# * Duration is not used as a predictor because it is missing for most occurrences.
# * Both log scales → a coefficient β means: a 1% increase in the predictor (+1) is associated with ≈ β% more victims (+1).

# %%
reg = occ[occ["event"].isin(TOP5)].dropna(subset=["log_crops_ha"]).copy()
reg["event"] = reg["event"].cat.remove_unused_categories()
X_NUM = ["log_crops_ha", "log_houses_destroyed", "log_houses_damaged", "log_evacuated",
         "log_deaths", "log_roads_m", "log_lost_cattle"]

f1 = "log_victims ~ " + " + ".join(X_NUM)
f2 = f1 + " + C(event, Treatment('Flood')) + C(season, Treatment('Dry (Nov–Apr)'))"
m1 = smf.ols(f1, data=reg).fit()
m2 = smf.ols(f2, data=reg).fit()

compare = pd.DataFrame({
    "Model": ["Model 1: impacts only", "Model 2: + hazard + season"],
    "n": [int(m1.nobs), int(m2.nobs)], "k predictors": [int(m1.df_model), int(m2.df_model)],
    "R²": [m1.rsquared, m2.rsquared], "Adj. R²": [m1.rsquared_adj, m2.rsquared_adj],
    "F": [m1.fvalue, m2.fvalue], "p (F)": [m1.f_pvalue, m2.f_pvalue],
    "AIC": [m1.aic, m2.aic], "RMSE (log scale)": [np.sqrt(m1.mse_resid), np.sqrt(m2.mse_resid)],
})
f_change = m2.compare_f_test(m1)
print(f"Partial F-test (does adding hazard + season improve the model?): F = {f_change[0]:.2f}, "
      f"p = {p_fmt(f_change[1])}")
save_table(compare.round(4), "t22_regression_model_comparison", index=False)

# %%
m2_robust = m2.get_robustcov_results(cov_type="HC3")  # heteroskedasticity-robust standard errors
coef = pd.DataFrame({"β": m2.params, "SE (HC3)": m2_robust.bse, "t": m2_robust.tvalues,
                     "p-value": m2_robust.pvalues,
                     "95% CI low": m2_robust.conf_int()[:, 0], "95% CI high": m2_robust.conf_int()[:, 1]},
                    index=m2.params.index)
coef.index = (coef.index.str.replace("C(event, Treatment('Flood'))[T.", "Hazard: ", regex=False)
                        .str.replace("C(season, Treatment('Dry (Nov–Apr)'))[T.", "Season: ", regex=False)
                        .str.replace("]", "", regex=False))
save_table(coef.round(4), "t23_regression_coefficients")

# %% [markdown]
# ### 8.3 Regression diagnostics
# Linearity & equal variance (residuals vs fitted, scale-location), normality (Q–Q), influential points (Cook's distance),
# multicollinearity (VIF < 5 is fine) and Breusch–Pagan test for heteroskedasticity.

# %%
Xv = sm.add_constant(reg[X_NUM])
vif = pd.DataFrame({"Variable": X_NUM,
                    "VIF": [variance_inflation_factor(Xv.values, i + 1) for i in range(len(X_NUM))]})
bp_lm, bp_p, _, _ = het_breuschpagan(m2.resid, m2.model.exog)
print(f"Breusch–Pagan: LM = {bp_lm:.1f}, p = {p_fmt(bp_p)} → "
      f"{'heteroskedasticity present: use HC3 robust SEs (done above)' if bp_p < ALPHA else 'equal variance OK'}")
display(save_table(vif.round(2), "t24_vif", index=False))

infl = m2.get_influence()
cooks = infl.cooks_distance[0]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
axes[0, 0].scatter(m2.fittedvalues, m2.resid, s=8, alpha=0.4, color="#2a78d6")
axes[0, 0].axhline(0, color="#e34948", lw=1)
axes[0, 0].set(title="Residuals vs fitted", xlabel="Fitted", ylabel="Residual")
sm.qqplot(m2.resid, line="45", fit=True, ax=axes[0, 1], markersize=3, alpha=0.5)
axes[0, 1].set_title("Normal Q–Q of residuals")
axes[1, 0].scatter(m2.fittedvalues, np.sqrt(np.abs(infl.resid_studentized_internal)), s=8, alpha=0.4,
                   color="#2a78d6")
axes[1, 0].set(title="Scale-location", xlabel="Fitted", ylabel="√|standardised residual|")
axes[1, 1].stem(cooks, markerfmt=",", basefmt=" ")
axes[1, 1].axhline(4 / len(reg), color="#e34948", lw=1, ls="--", label="4/n")
axes[1, 1].set(title="Cook's distance", xlabel="Observation", ylabel="Cook's D")
axes[1, 1].legend(frameon=False)
fig.tight_layout()
save_fig(fig, "f14_regression_diagnostics")
plt.show()
print(f"Influential points (Cook's D > 4/n): {(cooks > 4 / len(reg)).sum()} of {len(reg)}")

# %% [markdown]
# ### 8.4 Bonus — Logistic regression: what predicts a deadly disaster?
# Outcome: `any_death` = 1 if at least one death was recorded. Coefficients are reported as **odds ratios**.
# Droughts never record a death in this dataset (perfect separation — the odds ratio would be 0 with an infinite CI), so
# droughts are excluded from this model and the result is stated directly: **0 of 235 drought occurrences were deadly.**

# %%
reg_log = reg[reg["event"] != "Drought"].copy()
reg_log["event"] = reg_log["event"].cat.remove_unused_categories()
print(f"Drought occurrences with ≥1 death: {int(occ.loc[occ['event'] == 'Drought', 'any_death'].sum())}")
f_log = ("any_death ~ C(event, Treatment('Flood')) + C(season, Treatment('Dry (Nov–Apr)'))"
         " + log_houses_destroyed + log_victims")
logit = smf.logit(f_log, data=reg_log).fit(disp=False)
or_tab = pd.DataFrame({"Odds ratio": np.exp(logit.params),
                       "95% CI low": np.exp(logit.conf_int()[0]),
                       "95% CI high": np.exp(logit.conf_int()[1]),
                       "p-value": logit.pvalues})
or_tab.index = (or_tab.index.str.replace("C(event, Treatment('Flood'))[T.", "Hazard: ", regex=False)
                          .str.replace("C(season, Treatment('Dry (Nov–Apr)'))[T.", "Season: ", regex=False)
                          .str.replace("]", "", regex=False))
prob = logit.predict(reg_log)
auc = stats.mannwhitneyu(prob[reg_log["any_death"] == 1], prob[reg_log["any_death"] == 0]).statistic / (
    (reg_log["any_death"] == 1).sum() * (reg_log["any_death"] == 0).sum())
pred = (prob >= 0.5).astype(int)
acc = (pred == reg_log["any_death"]).mean()
print(f"n = {int(logit.nobs)}, McFadden pseudo-R² = {logit.prsquared:.3f}, AUC = {auc:.3f}, "
      f"accuracy at 0.5 = {acc:.3f} (baseline: {1 - reg_log['any_death'].mean():.3f})")
save_table(or_tab.round(4), "t25_logistic_odds_ratios")


# %% [markdown]
# ## 9. L08 — Time series: monthly disasters, decomposition & 12-month forecast (RQ3)
#
# ### 9.1 Build the monthly series and choose the analysis window
# The series is the **number of disaster occurrences per month** (hazard × province). The raw number of records is shown
# for comparison: it mostly reflects how detailed the reporting was (commune vs province level), not how many disasters
# happened.
#
# Two parts of the series are not comparable with the rest:
# * **1996–1999:** only 5–18 occurrences a year → a much sparser reporting system.
# * **2016:** the file was compiled in September 2016 and 2016 shows only 45 occurrences (vs. 170–314 a year in 2011–2015),
#   with several months at 0–2 — even though early 2016 had a severe El Niño drought. This is a **reporting lag**, not a real
#   drop.
#
# The time-series models therefore use **January 2000 – December 2015** (16 complete years, 192 months).

# %%
ts_occ = occ.groupby("year_month").size().reindex(MONTH_INDEX, fill_value=0).rename("occurrences")
ts_rec = (df.dropna(subset=["year_month"]).groupby("year_month").size()
            .reindex(MONTH_INDEX, fill_value=0).rename("records"))
ts_occ.index.freq = "MS"
pd.concat([ts_occ, ts_rec], axis=1).to_csv(DATA_DIR / "monthly_disaster_counts.csv",
                                           index_label="month")
yearly_occ = ts_occ.groupby(ts_occ.index.year).sum()
print("Occurrences per year:\n", yearly_occ.to_frame().T.to_string())

y = ts_occ[TS_START:TS_END].copy()
y.index.freq = "MS"

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
axes[0].plot(ts_rec.index, ts_rec, color="#52514e", lw=1.2)
axes[0].set(title="Records per month (raw rows — inflated by commune-level reporting)", ylabel="Records")
axes[1].plot(ts_occ.index, ts_occ, color="#2a78d6", lw=1.5)
axes[1].plot(ts_occ.index, ts_occ.rolling(12, center=True).mean(), color="#e34948", lw=2,
             label="12-month moving average")
for start, end, lab in [("1996-01-01", "1999-12-31", "sparse\nreporting"),
                        ("2016-01-01", "2016-09-30", "incomplete\n(2016)")]:
    axes[1].axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#e6e6e3", alpha=0.8)
    mid = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
    axes[1].text(mid, ts_occ.max() * 0.82, lab, ha="center", fontsize=8, color="#52514e")
axes[1].set(title="Disaster occurrences per month (analysis series; shaded = excluded from models)",
            ylabel="Occurrences")
axes[1].legend(frameon=False, loc="upper left")
fig.tight_layout()
save_fig(fig, "f15_monthly_series")
plt.show()

# %% [markdown]
# ### 9.2 Seasonal pattern and decomposition
# STL (Seasonal-Trend decomposition using LOESS) splits the series into **trend + seasonal + remainder** with a 12-month
# season. We decompose log1p(count) because the seasonal swings grow with the level (multiplicative pattern).

# %%
month_avg = y.groupby(y.index.month).agg(["mean", "sem"])
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(month_avg.index, month_avg["mean"], yerr=1.96 * month_avg["sem"], capsize=3,
       color=["#2a78d6" if 5 <= m <= 10 else "#eda100" for m in month_avg.index], width=0.7,
       error_kw={"ecolor": "#52514e", "lw": 1})
ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set(title="Average disaster occurrences by month, 2000–2015 (blue = wet season)",
       ylabel="Mean occurrences per month")
ax.grid(axis="x", visible=False)
save_fig(fig, "f16_monthly_profile")
plt.show()
save_table(month_avg.round(2), "t26_monthly_profile")

stl = STL(np.log1p(y), period=12, robust=True).fit()
fig = stl.plot()
fig.set_size_inches(11, 7)
fig.axes[0].set_title("STL decomposition of log1p(monthly disaster occurrences), 2000–2015")
save_fig(fig, "f17_stl_decomposition")
plt.show()

strength_trend = max(0, 1 - stl.resid.var() / (stl.trend + stl.resid).var())
strength_season = max(0, 1 - stl.resid.var() / (stl.seasonal + stl.resid).var())
seasonal_profile = pd.Series(stl.seasonal.groupby(stl.seasonal.index.month).mean().values, index=range(1, 13))
print(f"Strength of trend = {strength_trend:.2f},  strength of seasonality = {strength_season:.2f}  "
      "(0 = none, 1 = very strong)")
print(f"Peak month (seasonal component): {seasonal_profile.idxmax()},  lowest: {seasonal_profile.idxmin()}")
print(f"Trend level (back-transformed): {np.expm1(stl.trend.iloc[0]):.1f}/month in {y.index[0]:%Y-%m} → "
      f"{np.expm1(stl.trend.iloc[-1]):.1f}/month in {y.index[-1]:%Y-%m}")

# Linear trend test on yearly totals (Mann–Kendall-type check with Kendall's tau)
yt = yearly_occ.loc[2000:2015]
tau, p_tau = stats.kendalltau(yt.index, yt.values)
slope = stats.linregress(yt.index, yt.values)
print(f"Yearly totals 2000–2015: Kendall τ = {tau:.2f}, p = {p_fmt(p_tau)};  "
      f"OLS slope = {slope.slope:.1f} occurrences/year (R² = {slope.rvalue ** 2:.2f})")

# %% [markdown]
# ### 9.3 Stationarity check (ADF test)
# **H0:** the series has a unit root (non-stationary). If the level is non-stationary but the seasonally differenced series
# is stationary, a seasonal difference (D = 1) is appropriate for SARIMA.

# %%
for name, s in [("level", np.log1p(y)), ("seasonal difference (lag 12)", np.log1p(y).diff(12).dropna())]:
    adf = adfuller(s, autolag="AIC")
    print(f"ADF on log1p series, {name}: stat = {adf[0]:.3f}, p = {p_fmt(adf[1])} → {decision(adf[1])}")

# %% [markdown]
# ### 9.4 Model comparison on a 12-month hold-out
# Train on 2000-01 → 2014-12, test on the 12 months of 2015. Models are fitted on log1p(count) and back-transformed.
# Accuracy is measured on the original count scale with **RMSE** and **MAE**.
# * **Seasonal naïve** (benchmark): each month = the same month one year earlier.
# * **Holt–Winters** (additive damped trend + additive seasonality).
# * **SARIMA**: order chosen by AIC from a small grid.

# %%
H = 12
train, test = y.iloc[:-H], y.iloc[-H:]
ltrain = np.log1p(train)


def metrics(actual, pred):
    err = actual.values - np.asarray(pred)
    return np.sqrt(np.mean(err ** 2)), np.mean(np.abs(err))


def fit_hw(series):
    return ExponentialSmoothing(series, trend="add", damped_trend=True, seasonal="add",
                                seasonal_periods=12).fit(optimized=True)


def fit_sarima(series, order, sorder):
    return SARIMAX(series, order=order, seasonal_order=sorder, trend="c",
                   enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)


fc = {"Seasonal naïve": pd.Series(train.iloc[-12:].values, index=test.index)}
fc["Holt–Winters"] = np.expm1(fit_hw(ltrain).forecast(H)).clip(lower=0)

grid = []
for p in range(3):
    for q in range(3):
        for P in range(2):
            for Q in range(2):
                try:
                    grid.append(((p, 0, q), (P, 1, Q, 12), fit_sarima(ltrain, (p, 0, q), (P, 1, Q, 12)).aic))
                except Exception:
                    pass
best_order, best_sorder, best_aic = min(grid, key=lambda g: g[2])
print(f"Best SARIMA by AIC: SARIMA{best_order}×{best_sorder}, AIC = {best_aic:.1f}")
fc["SARIMA"] = np.expm1(fit_sarima(ltrain, best_order, best_sorder).forecast(H)).clip(lower=0)

acc_tab = pd.DataFrame([(m, *metrics(test, f)) for m, f in fc.items()], columns=["Model", "RMSE", "MAE"])
acc_tab = acc_tab.sort_values("RMSE").reset_index(drop=True)
print(f"Test period mean = {test.mean():.1f} occurrences/month")
save_table(acc_tab.round(2), "t27_forecast_accuracy", index=False)

# %%
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(y["2011-01-01":].index, y["2011-01-01":], color="#0b0b0b", lw=1.8, label="Actual")
for (m, f), col in zip(fc.items(), ["#52514e", "#1baf7a", "#2a78d6"]):
    ax.plot(f.index, f, lw=1.8, ls="--" if m == "Seasonal naïve" else "-", color=col, label=m)
ax.axvline(test.index[0], color="#52514e", lw=1, ls=":")
ax.set(title="12-month hold-out test (2015): forecasts vs. actual", ylabel="Occurrences per month")
ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper left")
save_fig(fig, "f18_holdout_forecasts")
plt.show()

# %% [markdown]
# ### 9.5 Final 12-month forecast (January – December 2016)
# The best model on the hold-out (excluding the naïve benchmark) is refitted on all of 2000–2015. 95% prediction intervals
# come from the model (SARIMA) or from 2,000 simulated paths (Holt–Winters), back-transformed to counts. Back-transforming a
# log forecast gives roughly the *median* expected count. The (incomplete) reported 2016 counts are overlaid for reference.

# %%
best_model = acc_tab.loc[acc_tab["Model"] != "Seasonal naïve", "Model"].iloc[0]
ly = np.log1p(y)
future_idx = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")
if best_model == "SARIMA":
    final = fit_sarima(ly, best_order, best_sorder)
    f = final.get_forecast(H)
    point, ci_f = f.predicted_mean, f.conf_int(alpha=ALPHA)
    lo_f, hi_f = ci_f.iloc[:, 0], ci_f.iloc[:, 1]
else:
    final = fit_hw(ly)
    point = final.forecast(H)
    sims = final.simulate(H, repetitions=2000, error="add", anchor="end", random_state=SEED)
    lo_f, hi_f = sims.quantile(ALPHA / 2, axis=1), sims.quantile(1 - ALPHA / 2, axis=1)

forecast = pd.DataFrame({"Month": future_idx.strftime("%Y-%m"),
                         "Forecast": np.expm1(np.asarray(point)).clip(0),
                         "95% PI low": np.expm1(np.asarray(lo_f)).clip(0),
                         "95% PI high": np.expm1(np.asarray(hi_f)).clip(0),
                         "Reported so far (incomplete)": ts_occ.reindex(future_idx).values})
print(f"Final model: {best_model};  forecast total for 2016 = {forecast['Forecast'].sum():.0f} occurrences "
      f"(reported in the file: {int(yearly_occ.get(2016, 0))})")
save_table(forecast.round(1), "t28_forecast_12_months", index=False)

# %%
fig, ax = plt.subplots(figsize=(11, 4.2))
hist = y["2011-01-01":]
ax.plot(hist.index, hist, color="#0b0b0b", lw=1.5, label="Observed 2011–2015")
ax.plot(future_idx, forecast["Forecast"], color="#2a78d6", lw=2.2, label=f"{best_model} forecast")
ax.fill_between(future_idx, forecast["95% PI low"], forecast["95% PI high"], color="#2a78d6",
                alpha=0.18, label="95% prediction interval")
rep = ts_occ["2016-01-01":]
ax.plot(rep.index, rep, color="#52514e", lw=1.2, ls=":", marker="o", markersize=3,
        label="Reported 2016 (incomplete)")
ax.set(title="12-month forecast of monthly disaster occurrences, 2016", ylabel="Occurrences per month")
ax.legend(frameon=False, loc="upper left", fontsize=9)
save_fig(fig, "f19_final_forecast")
plt.show()

# %% [markdown]
# ## 10. Summary of findings & limitations
#
# ### RQ1 — How do disaster duration and crop damage differ across hazard types?
# * **Duration differs strongly by hazard.** Droughts last longest (median 90 days, geometric mean 65 days), floods
#   next (median 22, geometric mean 16 days); fires, storms and lightning are mostly 1-day events.
#   Flood vs. drought: Welch t = −10.86, df = 153, p < 0.001 — floods last about **one quarter as long** as droughts
#   (ratio 0.25, 95% CI 0.20–0.32), Cohen's d = −1.41 (large). Mann–Whitney U agrees (p < 0.001, r = 0.78).
#   One-way ANOVA on log duration: F = 810.9, p < 0.001, η² = 0.77; Welch ANOVA and Kruskal–Wallis agree.
#   Tukey HSD: **Drought > Flood > {Fire, Storm, Lightning}**, with no difference among the last three.
# * **Crop damage is a flood and drought problem.** 75% of flood and 69% of drought occurrences damage crops, compared with
#   2% of storms and < 1% of fires and lightning. Flood vs. drought crop-damage rate is **not** significantly different
#   (difference 6.0 pp, 95% CI −1.4 to 13.4, z = 1.61, p = 0.108); flood vs. storm is (73 pp, p < 0.001).
#   ANOVA on log1p(crop damage): F = 703.9, p < 0.001, η² = 0.57; Tukey: **Flood > Drought > {Fire, Storm, Lightning}**.
#   Floods account for 1.88 million ha and droughts for 0.76 million ha of the recorded crop damage.
# * Two-way ANOVA: hazard type explains crop damage; season adds nothing on its own (p = 0.19) and the interaction is
#   significant but negligible (partial η² = 0.005).
#
# ### RQ2 — How are hazards linked to the monsoon season, and what predicts the number of victims?
# * **Hazard type and season are strongly associated:** χ²(4) = 349.0, p < 0.001, Cramér's V = 0.41 (moderate–strong).
#   Floods (94% wet season) and droughts (83%) are wet-season hazards; **fires are the dry-season hazard** (60% dry);
#   storms and lightning follow the overall split. Expected counts are all ≥ 87, so the test is valid.
# * **Multiple regression** on log1p(victims) (n = 2,102): R² = 0.417, adj. R² = 0.414. Adding hazard type and season
#   significantly improves the model (partial F = 45.0, p < 0.001). Holding the other variables constant, more
#   **evacuations** (β = 0.51), **damaged houses** (β = 0.45), **deaths** (β = 0.68), **destroyed houses** (β = 0.18) and
#   **road damage** (β = 0.15) predict more victims (all p < 0.01, HC3 robust SEs). Fires, storms, lightning and droughts
#   have fewer victims than floods with the same physical damage. Crop damage is correlated with victims on its own
#   (r = 0.32) but adds nothing once the other impacts are in the model (p = 0.23). VIF < 1.7 (no multicollinearity);
#   residuals are heteroskedastic (Breusch–Pagan p < 0.001), handled with robust SEs.
# * **Logistic regression** (deaths): lightning occurrences have **52× the odds** of being deadly compared with floods
#   (OR 51.6, 95% CI 30.5–87.3); wet-season occurrences have 1.66× the odds. AUC = 0.88. No drought was ever recorded as
#   deadly.
#
# ### RQ3 — Seasonal trend of monthly disasters and the 12-month forecast
# * The monthly series (2000–2015) has a **strong upward trend** (trend strength 0.74): from about 3 occurrences per month
#   in 2000 to about 18 per month in 2015; yearly totals rise by about 16.5 occurrences per year (Kendall τ = 0.80,
#   p < 0.001). Part of this rise is likely **better reporting**, not only more disasters.
# * **Seasonality is clear** (strength 0.58): occurrences peak in **April–September**, which combines the dry-season peak of
#   storms/lightning in April–May with the wet-season flood peak in September, and are lowest in December.
# * SARIMA(1,0,2)×(1,1,1)₁₂ on log1p counts gave the best 2015 hold-out accuracy (RMSE 10.95, MAE 8.46) — better than
#   the seasonal naïve benchmark (RMSE 12.67) and Holt–Winters (RMSE 14.58).
# * **Forecast for 2016:** about 305 occurrences, highest in April–July (≈ 34–38 per month) and lowest in
#   November–December (≈ 12–15 per month). Prediction intervals are wide (e.g. April: 13–108).
# * Poisson model for wet-season flood counts: **rejected** — the variance is 6.9× the mean (over-dispersion: many months
#   with no floods and a few months with very many). A negative binomial model would fit better.
#
# ### Limitations
# 1. **No monetary losses:** both loss columns are (almost) all zero, so the economic cost of disasters can't be studied.
# 2. **Rows are reports, not events:** we built *occurrences* (hazard × province × month) to avoid double-counting, but
#    this choice affects counts and sample sizes.
# 3. **Duration missing for 53% of records** (stored as 0); duration results rely on the recorded half, which may not be
#    representative.
# 4. **Reporting changes over time:** very sparse 1996–1999 and incomplete 2016; the upward trend partly reflects better
#    reporting.
# 5. **Data-entry errors:** three impossible crop values (Ratanakiri 2009) were removed; other errors may remain.
# 6. **Non-independence:** occurrences of the same large event in neighbouring provinces are related, so p-values may be
#    slightly too small. With p-values this small, the conclusions do not change.
# 7. **Zero-inflation:** most impact variables are 0 for most occurrences; log1p + non-parametric tests reduce but do not
#    remove this problem.
