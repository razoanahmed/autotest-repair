"""Detect errors in a CSV table with the authors' released SDCs.

Usage: python src/run_detection.py TABLE.csv [SDC_FILE] [OUT.tsv]
"""
import os
import sys
import time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import autotest_bridge as ab  # noqa: E402

if __name__ == "__main__":
    table_path = sys.argv[1]
    sdc_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        ab.AUTHORS_CODE, "results", "SDC", "rt_train_selected_sdc.csv")
    all_rules, rules = ab.load_rules(sdc_path)
    print(f"Rules in file: {len(all_rules)}; applied here: {len(rules)}")

    table = pd.read_csv(table_path, dtype=str, skipinitialspace=True)
    cols = ab.columns_from_table(table)
    t0 = time.time()
    found = ab.detect(cols, rules)
    print(f"Detection time: {time.time() - t0:.1f} s")
    print(found[["header", "outlier", "conf"]].to_string(index=False))
    if len(sys.argv) > 3:
        found.to_csv(sys.argv[3], sep="\t", index=False)
