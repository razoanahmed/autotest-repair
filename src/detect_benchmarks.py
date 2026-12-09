"""Run Auto-Test detection (released RT-Train SDCs) on benchmark columns.

Results are cached per column in results/detections/, so the script can be
stopped and restarted. Usage:
    python src/detect_benchmarks.py dirty      # the 87 columns with labelled errors
    python src/detect_benchmarks.py all        # all 2,398 benchmark columns
    python src/detect_benchmarks.py dirty 150  # stop after ~150 seconds
"""
import os
import sys
import time
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import autotest_bridge as ab  # noqa: E402
from benchmarks import load_benchmark  # noqa: E402

OUT = os.path.join(ab.ROOT, "results", "detections")
SDC_FILE = os.path.join(ab.AUTHORS_CODE, "results", "SDC", "rt_train_selected_sdc.csv")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "dirty"
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else float("inf")
    os.makedirs(OUT, exist_ok=True)
    _, rules = ab.load_rules(SDC_FILE)
    start, done, todo = time.time(), 0, 0
    for name in ["rt_bench", "st_bench"]:
        cols = load_benchmark(name)
        if which == "dirty":
            cols = cols[cols["errors"].str.len() > 0]
        for _, c in cols.iterrows():
            path = os.path.join(OUT, f"{name}_{c.col_index}.pkl")
            if os.path.exists(path):
                done += 1
                continue
            if time.time() - start > budget:
                todo += 1
                continue
            one = c[["header", "dist_val"]].to_frame().T.reset_index(drop=True)
            n_proc = int(os.environ.get("NPROC", "1"))
            matched = ab.match(one, rules, n_proc)
            found = ab.detect(one, rules, n_proc=n_proc, keep_all=True, matched=matched)
            with open(path, "wb") as f:
                pickle.dump({"flagged": found[["outlier", "conf", "SDC"]].to_dict("records"),
                             "applicable": ab.applicable_rules(matched[0], rules, 0)}, f)
            done += 1
    print(f"columns done: {done}, still to do: {todo}, time: {time.time() - start:.0f} s")
