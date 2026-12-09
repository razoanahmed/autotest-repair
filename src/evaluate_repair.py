"""Evaluate repair on the 89 labelled benchmark errors (detection given: the
true error positions are known, so repair is measured on its own).

Outputs results/repair_per_error.csv and results/repair_summary.csv.
"""
import os
import sys
import pickle

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import autotest_bridge as ab  # noqa: E402
from benchmarks import load_benchmark, load_labels  # noqa: E402
import repair as rp  # noqa: E402

DET = os.path.join(ab.ROOT, "results", "detections")


def load_columns():
    cols = {}
    for name in ["rt_bench", "st_bench"]:
        for _, c in load_benchmark(name).iterrows():
            cols[(name, c.col_index)] = c.dist_val
    return cols


def score(df, method):
    out = df[method]
    rep = df.correct_value != ""
    made = out.notna()
    correct = made & (out == df.correct_value)
    p = correct.sum() / made.sum() if made.sum() else 0.0
    r = correct.sum() / rep.sum()
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"method": method, "repairs_made": int(made.sum()), "correct": int(correct.sum()),
            "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "abstained_on_no_repair": f"{int((~made & ~rep).sum())}/{int((~rep).sum())}"}


if __name__ == "__main__":
    vocab = rp.Vocabulary(os.path.join(ab.MODELS, "GLoVe", "glove.6B.50d.txt"))
    cols = load_columns()
    labels = load_labels()
    rows = []
    for _, e in labels.iterrows():
        with open(os.path.join(DET, f"{e.benchmark}_{e.col_index}.pkl"), "rb") as f:
            det = pickle.load(f)
        values = cols[(e.benchmark, e.col_index)]
        flagging = [d["SDC"] for d in det["flagged"] if d["outlier"] == e.error]
        domain = flagging or det["applicable"]
        ours, why = rp.repair_sdc(e.error, values, domain, vocab)
        strict, _ = rp.repair_sdc(e.error, values, domain, vocab, strict=True)
        dic, _ = rp.repair_dictionary(e.error, values, vocab)
        near, _ = rp.repair_nearest_in_column(e.error, values)
        rows.append({**e.to_dict(), "flagged_by_autotest": bool(flagging),
                     "n_domain_sdcs": len(domain), "sdc_types": ",".join(sorted({r[0][0] for r in domain})),
                     "sdc_repair": ours, "sdc_repair_strict": strict, "dictionary": dic,
                     "nearest_in_column": near, "sdc_repair_info": why})
    df = pd.DataFrame(rows)
    # Hybrid: SDC-guided repair where an SDC covers the column, dictionary repair elsewhere.
    df["hybrid"] = [s if n > 0 else d for s, n, d in zip(df.sdc_repair, df.n_domain_sdcs, df.dictionary)]
    df.to_csv(os.path.join(ab.ROOT, "results", "repair_per_error.csv"), index=False)

    methods = ["sdc_repair", "sdc_repair_strict", "hybrid", "dictionary", "nearest_in_column"]
    summary = [dict(score(df, m), subset="all 89 errors") for m in methods]
    covered = df[df.n_domain_sdcs > 0]
    summary += [dict(score(covered, m), subset=f"{len(covered)} errors in columns an SDC covers")
                for m in methods]
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(ab.ROOT, "results", "repair_summary.csv"), index=False)
    print(f"errors flagged by Auto-Test: {int(df.flagged_by_autotest.sum())}/89; "
          f"errors in a column covered by >=1 SDC: {len(covered)}/89")
    print(summary.to_string(index=False))
