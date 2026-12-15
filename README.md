# Who escapes? Heterogeneous effects of the Graduation program by baseline poverty

Aleksa Tunguz, University of Toronto

Code for my ECO1465 (Applied Causal Machine Learning, University of Toronto) final project.
It uses the six-country Graduation program RCT of Banerjee et al. (2015, *Science*) to ask
whether the program's effects differ with how poor a household was at baseline, and whether
that gap widens over time. The analysis uses the five full-compliance countries and holds
India out as a check.

One command builds the data, runs every model, writes every table and figure, and compiles
the paper.

## Setup

1. Python 3.11 or newer. Create a virtual environment and install the packages:

   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)
   source .venv/bin/activate       (macOS / Linux)
   pip install -r requirements.txt
   ```

2. Download the replication package for Banerjee et al. (2015) and put these three files in
   `data/` (a prefix on the file names is fine):
   - `pooled_hh_postanalysis.dta`
   - `pooled_hh_baseline_sumstats.dta`
   - `pooled_mb.dta`

   The data are not included in this repository.

3. Optional: a LaTeX installation (TeX Live or MiKTeX) to compile the paper.

## Running

```
python run_all.py --quick     # test run in a few minutes; numbers are not final
python run_all.py             # full run
```

Other options: `--from 06b` restarts from a step, `--only 09` runs one step, `--jobs 8`
limits the CPU cores used, and `--no-paper` skips LaTeX. The full run takes about 15 to 25
minutes on a 16-core machine; most of that is step 06b (100 sample splits). Each run writes
a log to `output/logs/`.

Each script is split into sections marked `# %%`, so it can also be run cell by cell in
VS Code or Spyder once the earlier steps have produced their intermediate files.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 01 | `01_build_data.py` | Builds the analysis file: baseline variables, the equal-weight poverty index, outcome indices, design propensity |
| 02 | `02_design.py` | Balance, attrition, spillovers, replication of the authors' Table 3, experimental benchmark |
| 02a | `02a_describe.py` | Site table, descriptive table by arm and round, map, raw trajectories, index figure |
| 03 | `03_poverty_index.py` | Lasso/Ridge/OLS, pruned tree, bagging, random forest, boosting; learned and ML versions of the poverty index |
| 03b | `03b_index_validity.py` | Six validity checks of the poverty index |
| 04 | `04_benchmark.py` | Benchmark Exercise: biased sample (Recipe B), IPW, doubly robust, DML, causal forest, DoWhy |
| 05 | `05_het_index.py` | Doubly robust scores; effects by poverty quintile, gradients, quadratic tests, RATE |
| 06 | `06_het_ml.py` | Meta-learners, LinearDML and causal forest; variable-by-variable tests |
| 06b | `06b_generic_ml.py` | Generic ML inference (BLP, GATES, CLAN) over 100 village splits |
| 07 | `07_qte.py` | Replication of the authors' quantile effects (Table 5) |
| 08 | `08_level2.py` | Level 2: does the poverty gradient widen between endlines? Asset dynamics |
| 09 | `09_costbenefit.py` | Benefit-cost ratios by poverty tercile |
| 10 | `10_robustness.py` | Lee bounds, India holdout, alternative rankings, country-by-country, precision |
| 10b | `10b_effmod.py` | Gradient holding household size, composition, health and stratum fixed |
| 11 | `11_numbers.py` | Writes the numbers quoted in the paper as LaTeX macros |
| 12 | `12_export.py` | Excel workbook of all tables and a household-level results file |

`config.py` holds the settings (seed 2026, five village-grouped folds, 500 bootstrap draws,
100 sample splits, program costs), `utils.py` the shared estimation and table functions, and
`plotstyle.py` the figure style. Standard errors are clustered at the unit of randomization
throughout.

## Output

| Location | Contents |
|---|---|
| `output/tables/` | LaTeX tables and `numbers.tex`, read by the paper |
| `output/tables_csv/` | The same tables as CSV |
| `output/figures/` | Figures as PDF and PNG |
| `output/results.xlsx` | All tables in one workbook, plus every number quoted in the text |
| `output/data/household_results.csv` | One row per experimental household: poverty indices, outcomes and the doubly robust scores (codebook alongside) |
| `paper/main.pdf` | The compiled paper (`paper/` is the LaTeX source; each run refreshes its `tables/` and `figures/`) |

## Reference

Banerjee, A., Duflo, E., Goldberg, N., Karlan, D., Osei, R., Parienté, W., Shapiro, J.,
Thuysbaert, B. and Udry, C. (2015). A multifaceted program causes lasting progress for the
very poor: Evidence from six countries. *Science*, 348(6236).
