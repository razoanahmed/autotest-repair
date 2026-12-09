"""Load the authors' RT-Bench and ST-Bench and our repair labels."""
import ast
import os
import re
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "autotest_original", "benchmarks")
LABELS = os.path.join(ROOT, "data", "labels", "benchmark_repairs.csv")


def _parse(cell):
    if not isinstance(cell, str) or cell.strip() in ("", "[]"):
        return []
    try:
        return ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        # one ST-Bench cell holds a spreadsheet formula leftover: ['refridgerator'+C1187]
        return re.findall(r"'([^']*)'", cell)


def load_benchmark(name):
    """One row per column: benchmark, col_index, header, dist_val, errors."""
    df = pd.read_csv(os.path.join(BENCH_DIR, f"{name}.csv"), dtype=str)
    df = df[df["dist_val"].notna()].copy()
    df["dist_val"] = df["dist_val"].apply(_parse).apply(lambda vals: [str(v) for v in vals])
    df["errors"] = df["ground_truth"].apply(_parse)
    df["benchmark"] = name
    df = df.rename(columns={"index": "col_index"})
    return df[["benchmark", "col_index", "header", "dist_val", "errors"]].reset_index(drop=True)


def load_labels():
    return pd.read_csv(LABELS, dtype=str, keep_default_na=False)
