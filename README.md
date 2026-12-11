# From Error Detection to Error Repair with Semantic-Domain Constraints

Final project for CS 9866 (Topics in Data Management), Western University, Fall 2026.
Khandakar Razoan Ahmed

This project extends **Auto-Test** (Chen et al., SIGMOD 2025), which learns
Semantic-Domain Constraints (SDCs) and uses them to *detect* errors in table
columns. Auto-Test does not fix the errors it finds. Here I use the same learned
SDCs to *repair* errors: for a wrong value I generate candidate replacements, keep
only those the SDC accepts as part of the column's domain, rank them, and abstain
when no good candidate exists.

The report is in `report/report.pdf`.

## Main results

Repair is measured with the true error positions given, so it is evaluated on its own.

**Benchmark errors** (89 labelled errors from RT-Bench and ST-Bench; 51 can be repaired, 38 cannot):

| Method | Repairs | Correct | Precision | Recall | Correct abstentions |
|---|---|---|---|---|---|
| SDC-guided repair | 24 | 18 | 0.75 | 0.35 | 37 / 38 |
| Hybrid (SDC, else dictionary) | 53 | 35 | 0.66 | 0.69 | 34 / 38 |
| Dictionary only | 57 | 37 | 0.65 | 0.73 | 31 / 38 |
| Nearest value in column | 89 | 7 | 0.08 | 0.14 | 0 / 38 |

**Cleaning datasets** (1,531 distinct errors in beers, flights, hospital and tax; not used to design the method):

| Method | Repairs | Correct | Wrong | Precision | Recall |
|---|---|---|---|---|---|
| SDC-guided repair | 29 | 27 | 2 | 0.93 | 0.02 |
| Hybrid | 457 | 232 | 225 | 0.51 | 0.15 |
| Dictionary only | 458 | 235 | 223 | 0.51 | 0.15 |
| Nearest value in column | 1,531 | 323 | 1,208 | 0.21 | 0.21 |
| Most frequent value | 1,477 | 54 | 1,423 | 0.04 | 0.04 |

SDC-guided repair is very precise but only works where a learned SDC covers the
column, and the released SDCs cover few columns. See the report for details,
including the first (pre-revision) results in `results/*_v1.csv`.

## Repository layout

```
setup.sh                    downloads the authors' code and models, creates the Python environment
requirements.txt            Python packages (Python 3.10)
src/
  autotest_bridge.py        runs the authors' released SDCs in a modern Python environment
  run_detection.py          detect errors in any CSV table
  benchmarks.py             loads RT-Bench / ST-Bench and the repair labels
  repair.py                 SDC-guided repair and the baselines
  detect_benchmarks.py      runs detection on the benchmark columns (cached)
  evaluate_repair.py        evaluation on the 89 benchmark errors
  evaluate_cleaning.py      evaluation on the cleaning datasets
data/
  labels/benchmark_repairs.csv           correct value for each benchmark error (my labels)
  labels/benchmark_repairs_reviewed.csv  the reviewed labelling sheet
  raw/cleaning/                          dirty and clean versions of 6 datasets (from the Raha benchmark)
results/                    detection caches, per-error results and summaries
report/                     LaTeX source and PDF of the report
```

`autotest_original/`, `models/` and `.venv/` are created by `setup.sh` and are not
part of the repository.

## How to run

Needs Python 3.10 (on macOS: `brew install python@3.10`), git, curl and unzip.

```bash
./setup.sh                                   # once; downloads about 2 GB
.venv/bin/python src/run_detection.py \
    autotest_original/code/AutoTest/unit_test/example.csv \
    autotest_original/code/AutoTest/results/SDC/rt_train_selected_sdc.csv
.venv/bin/python src/detect_benchmarks.py dirty   # detection on the 87 dirty benchmark columns
.venv/bin/python src/evaluate_repair.py           # results/repair_summary.csv
.venv/bin/python src/evaluate_cleaning.py         # results/cleaning_repair_summary.csv
```

Detection results are already in `results/`, so the two evaluation scripts can be
run directly after `setup.sh`.

## Notes

- 470 of the 505 released SDCs are used. The 35 Sherlock-based rules need
  TensorFlow 1.15, which does not run on Apple Silicon, so they are skipped.
  On the authors' demo table, the confidences of the remaining rules match the
  authors' published output exactly.
- The cleaning datasets come from the Raha project (https://github.com/BigDaMa/raha);
  Apache 2.0 license, see `data/raw/cleaning/RAHA_LICENSE.md`. Adult, food and soccer were not available
  with clean versions, so they are not used.
- Auto-Test: Q. Chen et al., "Auto-Test: Learning Semantic-Domain Constraints for
  Unsupervised Error Detection in Tables", Proc. ACM Manag. Data 3(3), 2025.
  Code: https://github.com/qixuchen/AutoTest
