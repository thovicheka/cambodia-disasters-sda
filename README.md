# Statistical Analysis of Natural Disasters, Seasonal Patterns, and Crop Losses in Cambodia (1996–2016)

CADT — Statistical Data Analysis final project. Lecturer: Asst. Prof. Dr. PHAUK Sokkhey.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Cambodia_Disasters_SDA.ipynb     # then Kernel → Restart & Run All (≈1 min)
```
`analysis.py` holds the same code as the notebook, as a plain script.

## Folder contents
| Path | What it is |
|---|---|
| `Cambodia_Disasters_SDA.ipynb` | Full analysis, L01–L08, already executed with outputs |
| `data/raw/di_report-cambodia.xls` | Original UNDRR/NCDM file (untouched) |
| `data/cambodia_disasters_clean_records.csv` | Cleaned record-level data (8,829 rows) — Checkpoint 1 deliverable |
| `data/cambodia_disaster_occurrences.csv` | Analysis dataset: 2,219 occurrences (hazard × province × month) |
| `data/monthly_disaster_counts.csv` | Monthly time series (occurrences and raw records) |
| `tables/t01–t28_*.csv` | Every results table, numbered in notebook order |
| `figures/f01–f19_*.png` | Every chart, numbered in notebook order |

## Changes from the proposal (the team needs to agree on these)
1. **Unit of analysis = disaster *occurrence* (hazard × province × month), not one row.** One row is one *report*, often
   at commune level: the 2013 flood alone has 874 rows. Some events also have a province total row *and* commune rows,
   so adding rows double-counts. Records are still used for the L01/L02 descriptive statistics.
2. **Duration = 0 is treated as "not recorded".** 53% of records have duration 0, which is not a real duration.
3. **Three impossible crop values removed:** 1,132,241 ha, 676,457 ha and 539,477 ha in single Ratanakiri records
   (2009). Ratanakiri's whole land area is about 1.08 million ha.
4. **Time series and Poisson use 2000–2015 only.** 1996–1999 has very sparse reporting, and 2016 is incomplete
   (45 occurrences, compared with 170–314 a year before). So the forecast is for **January–December 2016**.
5. **Drought is left out of the logistic regression**, because no drought has any recorded deaths (perfect separation).

## Key results (draft — check before using in the report)
| RQ | Result |
|---|---|
| RQ1 duration | Drought (median 90 days) > Flood (22 days) > Fire/Storm/Lightning (1 day). Flood vs drought: Welch t = −10.86, p < 0.001, floods last 0.25× as long. ANOVA η² = 0.77 |
| RQ1 crops | 75% of floods and 69% of droughts damage crops (difference not significant, p = 0.108), vs. 2% of storms. ANOVA η² = 0.57, Tukey: Flood > Drought > others |
| RQ2 season | χ²(4) = 349.0, p < 0.001, Cramér's V = 0.41. Floods and droughts happen in the wet season; fires in the dry season |
| RQ2 victims | Multiple regression adj. R² = 0.41. Evacuations, damaged/destroyed houses, deaths and road damage predict victims. Lightning has 52× the odds of a death compared with floods |
| RQ3 | Strong upward trend (≈3/month in 2000 → 18/month in 2015) with an April–September peak. SARIMA(1,0,2)(1,1,1)₁₂ is best (2015 hold-out RMSE 10.95 vs. naïve 12.67). 2016 forecast ≈ 305 occurrences |

## Mapping to team roles (from the brief)
| Role | Notebook sections | Tables / figures |
|---|---|---|
| Project Manager | §2 L01, §4 L03 | t03–t07, t09–t11, f08–f10 |
| Data Engineer | §1 Cleaning, §3 L02 | t01, t02, t08, f01–f07 |
| Statistician A | §5 L04, §7 L06 | t12, t13, t19, t20, f13 |
| Statistician B | §6 L05, §8 L07 | t14–t18, t21–t25, f11, f12, f14 |
| Reviewer | §9 L08, §10 Summary | t26–t28, f15–f19 |

## Still to do
- Team review of the results and of the 5 changes above
- Final report (10–15 page PDF), with a contribution % table and an AI-use statement
- 10-minute slide deck
