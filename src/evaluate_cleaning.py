"""Held-out evaluation of repair on data-cleaning datasets with clean versions
(Raha benchmark copies of beers, flights, hospital, tax). The repair method was
not tuned on these datasets.

Scope: categorical text columns (at most 100 distinct clean values, mostly not
numbers). Unit: each distinct (column, dirty value, clean value) error. The true
error positions are given, so repair is measured on its own.
Usage: python src/evaluate_cleaning.py [seconds]   (detection results are cached)
"""
import os
import re
import sys
import time
import pickle

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import autotest_bridge as ab  # noqa: E402
import repair as rp  # noqa: E402

DATA = os.path.join(ab.ROOT, "data", "raw", "cleaning")
CACHE = os.path.join(ab.ROOT, "results", "cleaning_detections_v2")
DATASETS = ["beers", "flights", "hospital", "tax"]
NUMERIC = re.compile(r"^[\s\d.,:\-+/$%]*$")
SDC_FILE = os.path.join(ab.AUTHORS_CODE, "results", "SDC", "rt_train_selected_sdc.csv")


def categorical_columns(dirty, clean):
    for col in dirty.columns:
        vals = clean[col]
        if vals.nunique() > 100 or vals.apply(lambda v: bool(NUMERIC.match(v))).mean() > 0.5:
            continue
        yield col


def errors(dirty, clean, col):
    m = dirty[col] != clean[col]
    return list(dict.fromkeys(zip(dirty.loc[m, col], clean.loc[m, col])))


def applicable(dataset, col, values, rules):
    path = os.path.join(CACHE, f"{dataset}__{re.sub(r'[^a-z0-9_]', '_', col.lower())}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    one = pd.DataFrame([{"header": col, "dist_val": values}])
    matched = ab.match(one, rules, n_proc=1)
    found = ab.detect(one, rules, n_proc=1, keep_all=True, matched=matched)
    res = {"applicable": ab.applicable_rules(matched[0], rules, 0),
           "flagged": found[["outlier", "conf", "SDC"]].to_dict("records")}
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return res


def score(df, method):
    out = df[method]
    made = out.notna()
    correct = made & (out == df.clean)
    p = correct.sum() / made.sum() if made.sum() else 0.0
    r = correct.sum() / len(df) if len(df) else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"method": method, "errors": len(df), "repairs_made": int(made.sum()),
            "correct": int(correct.sum()), "wrong": int((made & ~correct).sum()),
            "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


if __name__ == "__main__":
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else float("inf")
    start = time.time()
    os.makedirs(CACHE, exist_ok=True)
    _, rules = ab.load_rules(SDC_FILE)
    vocab = rp.Vocabulary(os.path.join(ab.MODELS, "GLoVe", "glove.6B.50d.txt"))
    rows, pending = [], 0
    for ds in DATASETS:
        dirty = pd.read_csv(os.path.join(DATA, ds, "dirty.csv"), dtype=str, keep_default_na=False)
        clean = pd.read_csv(os.path.join(DATA, ds, "clean.csv"), dtype=str, keep_default_na=False)
        clean.columns = dirty.columns                      # some files name columns differently
        for col in categorical_columns(dirty, clean):
            errs = errors(dirty, clean, col)
            if not errs:
                continue
            if time.time() - start > budget:
                pending += 1
                continue
            values = [v for v in dirty[col].unique().tolist() if v != ""]
            # Which SDCs cover the column is decided on its frequent values (seen at
            # least twice): typos are rare, so counting each distinct typo as much as
            # a correct value hides the column's domain.
            counts = dirty[col][dirty[col] != ""].value_counts()
            core = counts[counts >= 2].index.tolist() or values
            det = applicable(ds, col, core, rules)
            most_frequent = dirty[col][dirty[col] != ""].value_counts().idxmax()
            for bad, good in errs:
                flagging = [d["SDC"] for d in det["flagged"] if d["outlier"] == bad]
                domain = flagging or det["applicable"]
                ours, why = rp.repair_sdc(bad, values, domain, vocab)
                dic, _ = rp.repair_dictionary(bad, values, vocab)
                near, _ = rp.repair_nearest_in_column(bad, values)
                rows.append({"dataset": ds, "column": col, "dirty": bad, "clean": good,
                             "flagged_by_autotest": bool(flagging), "n_domain_sdcs": len(domain),
                             "sdc_repair": ours, "dictionary": dic, "nearest_in_column": near,
                             "most_frequent": most_frequent if most_frequent != bad else None,
                             "sdc_repair_info": why})
    if pending:
        print(f"stopped early: {pending} columns still to process; run again")
        sys.exit(0)
    df = pd.DataFrame(rows)
    # Hybrid: SDC-guided repair where an SDC covers the column, dictionary repair elsewhere.
    df["hybrid"] = [s if n > 0 else d for s, n, d in zip(df.sdc_repair, df.n_domain_sdcs, df.dictionary)]
    df.to_csv(os.path.join(ab.ROOT, "results", "cleaning_repair_per_error.csv"), index=False)
    methods = ["sdc_repair", "hybrid", "dictionary", "nearest_in_column", "most_frequent"]
    summary = []
    for ds, g in [("all", df)] + list(df.groupby("dataset")):
        for m in methods:
            summary.append(dict(score(g, m), dataset=ds))
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(ab.ROOT, "results", "cleaning_repair_summary.csv"), index=False)
    print(summary.to_string(index=False))
