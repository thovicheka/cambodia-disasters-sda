# Statistical Analysis of Natural Disasters, Seasonal Patterns, and Crop Losses in Cambodia (1996–2016)

CADT — Statistical Data Analysis final project. Lecturer: Asst. Prof. Dr. PHAUK Sokkhey.

## Report and slides
| Deliverable | Link |
|---|---|
| Final report (draft) | <https://claude.ai/artifact/CyDArJp6kFJzXTEi1cwSQx> |
| Presentation slides (12 slides, speaker notes included) | <https://claude.ai/artifact/P3XPpCy9jqymwwBCE6j8Af> |
| Presentation slides — Google Slides copy (anyone with the link can open it) | <https://docs.google.com/presentation/d/1rfottGwbeLziSDwkBW0RbV32cMlkdBl9B6kS_HUiVFQ/edit?usp=sharing> |

The two claude.ai pages are private: ask the owner to share them with you from each page's **Share** menu. Export the
report as PDF and the slides as PowerPoint or PDF from **Share › Export**. The Google Slides file is a separate copy of
the deck: edits there and on the claude.ai deck do not sync, so agree on which one the team edits. If the analysis
changes, update the numbers in the report and the slides.

## How to run

You need **Python 3.10 – 3.14** (check with `python --version`; on macOS/Linux it may be `python3`).
Get it from <https://www.python.org/downloads/> — on Windows, tick **"Add python.exe to PATH"** in the installer.

### 1. Get the project
```bash
git clone https://github.com/thovicheka/cambodia-disasters-sda.git
cd cambodia-disasters-sda
```
(or download the ZIP from GitHub, unzip it, and open a terminal **inside** the unzipped folder)

### 2. Create a virtual environment and install the packages (one time only)

**Windows (PowerShell or Command Prompt)**
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
If PowerShell says "running scripts is disabled", run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Anaconda users:** open *Anaconda Prompt*, `cd` into the folder, and just run `pip install -r requirements.txt`.

### 3. Run it
```bash
jupyter notebook Cambodia_Disasters_SDA.ipynb    # then Kernel → Restart & Run All (≈ 1 min)
```
or, without Jupyter, run the same code as a plain script:
```bash
python analysis.py
```
Next time, only activate the environment (`.venv\Scripts\activate` or `source .venv/bin/activate`) and run step 3.

**VS Code:** open the folder, open the notebook, and pick the `.venv` interpreter as the kernel (top-right).

### 4. Check that it worked
The last line printed by the notebook/script must be:
```
Final model: SARIMA;  forecast total for 2016 = 305 occurrences (reported in the file: 45)
```
and `tables/` (28 files) and `figures/` (19 files) are regenerated. If you see this, your results are the same as
everyone else's. (Tested on Python 3.11 with the oldest allowed package versions and on Python 3.13/3.14 with the newest.
Only fonts in the figures and the last decimal places of a few numbers can differ between laptops.)

### Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'statsmodels'` (or pandas, …) in Jupyter | The notebook is using a different Python than the one you installed into. Activate `.venv` **before** starting `jupyter notebook`, or choose the `.venv` kernel in VS Code |
| `ImportError: Missing optional dependency 'xlrd'` | `pip install -r requirements.txt` was not run inside the active environment |
| `Raw data not found at …` | Run from inside the project folder, and don't move or rename `data/raw/di_report-cambodia.xls` |
| `pip` not found / `python` opens the Microsoft Store (Windows) | Reinstall Python from python.org with "Add python.exe to PATH" ticked, then open a new terminal |

### Working on it as a team
Running the notebook rewrites every file in `tables/`, `figures/` and `data/`, and the notebook's own outputs.
To avoid merge conflicts, **don't commit those regenerated files unless you changed the analysis**, and agree that
only one person edits `Cambodia_Disasters_SDA.ipynb` at a time (notebooks merge badly). To throw away regenerated outputs:
`git checkout -- tables figures data Cambodia_Disasters_SDA.ipynb` (this also discards your notebook edits).

`analysis.py` holds the same code as the notebook — if you change one, change the other.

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
- Report: fill in member names and contribution % (Appendix A), check the AI-use statement, export to PDF
- Slides: fill in team names and presentation date on the cover, rehearse with the speaker notes
