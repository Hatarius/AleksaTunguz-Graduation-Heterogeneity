"""Run the full pipeline and compile the paper.

    python run_all.py              full run
    python run_all.py --quick      quick test run (few bootstrap draws and splits)
    python run_all.py --from 06b   restart from a step, reusing earlier outputs
    python run_all.py --only 09    run a single step
    python run_all.py --jobs 8     limit the number of CPU cores
    python run_all.py --no-paper   skip compiling the paper

Each step's output is logged to output/logs/.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
STEPS = [
    "01_build_data",
    "02_design",
    "02a_describe",
    "03_poverty_index",
    "03b_index_validity",
    "04_benchmark",
    "05_het_index",
    "06_het_ml",
    "06b_generic_ml",
    "07_qte",
    "08_level2",
    "09_costbenefit",
    "10_robustness",
    "10b_effmod",
    "11_numbers",
    "12_export",
]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--quick", action="store_true", help="fast setup check with few bootstrap draws and splits")
ap.add_argument("--from", dest="start", help="first step to run, e.g. 06b")
ap.add_argument("--only", help="run only this step, e.g. 09")
ap.add_argument("--jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
ap.add_argument("--no-paper", action="store_true", help="do not compile the paper")
a = ap.parse_args()

steps = STEPS
if a.only:
    steps = [s for s in STEPS if s.startswith(a.only)]
elif a.start:
    i = next((i for i, s in enumerate(STEPS) if s.startswith(a.start)), None)
    if i is None:
        sys.exit(f'Unknown step {a.start}. Steps: {", ".join(s.split("_")[0] for s in STEPS)}')
    steps = STEPS[i:]
if not steps:
    sys.exit("No matching step.")

env = dict(
    os.environ,
    PYTHONUTF8="1",
    PROJECT2_QUICK="1" if a.quick else "0",
    PROJECT2_JOBS=str(a.jobs),
    MPLBACKEND="Agg",
    PYTHONWARNINGS="ignore",
)
logs = ROOT / "output" / "logs"
logs.mkdir(parents=True, exist_ok=True)
log_path = logs / f"run_{datetime.now():%Y%m%d_%H%M}{'_quick' if a.quick else ''}.log"

numbers = ROOT / "output" / "intermediate" / "numbers.json"
if steps[0] == STEPS[0] and numbers.exists():
    numbers.unlink()  # a run from step 01 rebuilds every quoted number

print(f"{'QUICK' if a.quick else 'FULL'} run of {len(steps)} steps; log: {log_path.relative_to(ROOT)}")
t_all = time.time()
with open(log_path, "w", encoding="utf-8") as log:
    for s in steps:
        t0 = time.time()
        print(f"  {s:22s} ...", end="", flush=True)
        log.write(f"\n===== {s} =====\n")
        log.flush()
        r = subprocess.run(
            [sys.executable, f"{s}.py"], cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        dt = time.time() - t0
        if r.returncode != 0:
            print(f" FAILED after {dt:.0f}s. See the end of {log_path.name}.")
            sys.exit(1)
        print(f" done ({dt / 60:.1f} min)")

    if not a.no_paper:
        pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
        if pdflatex and bibtex:
            paper = ROOT / "paper"
            # refresh the paper's copies of the tables and figures from this run
            shutil.copytree(ROOT / "output" / "tables", paper / "tables", dirs_exist_ok=True)
            (paper / "figures").mkdir(exist_ok=True)
            for f in (ROOT / "output" / "figures").glob("*.pdf"):
                shutil.copy2(f, paper / "figures" / f.name)
            for doc in ["main"]:
                if not (paper / f"{doc}.tex").exists():
                    continue
                print(f'  compiling {doc + ".tex":13s}...', end="", flush=True)
                for cmd in (
                    [pdflatex, "-interaction=nonstopmode", f"{doc}.tex"],
                    [bibtex, doc],
                    [pdflatex, "-interaction=nonstopmode", f"{doc}.tex"],
                    [pdflatex, "-interaction=nonstopmode", f"{doc}.tex"],
                ):
                    subprocess.run(cmd, cwd=paper, stdout=log, stderr=subprocess.STDOUT)
                ok = (paper / f"{doc}.pdf").exists()
                print(f" done (paper/{doc}.pdf)" if ok else " failed; see the log")
        else:
            print("  pdflatex/bibtex not found: skipped the paper (tables and figures are in output/)")

print(f"Finished in {(time.time() - t_all) / 60:.1f} minutes.")
print(
    "Results: output/results.xlsx, output/tables_csv/, output/figures/*.png, output/data/household_results.csv"
)
