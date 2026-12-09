"""Load the authors' Auto-Test code (commit 4acf65c) in a modern Python 3.10
environment, without TensorFlow (Sherlock).

Only rules whose detectors run here are applied:
GloVe embedding ("embed"), Sentence-BERT ("sbert"), Doduo, regex "pattern",
"validator" and dataprep ("pyfunc") rules. Only Sherlock ("cta") rules are skipped.
"""
import os
import sys
import ast
import types

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # models are loaded from models/, never downloaded
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTHORS_CODE = os.path.join(ROOT, "autotest_original", "code", "AutoTest")
MODELS = os.path.join(ROOT, "models")
SBERT_MODEL = os.path.join(MODELS, "all-MiniLM-L6-v2")
SUPPORTED_TYPES = {"embed", "sbert", "pattern", "validator", "pyfunc", "doduo"}

sys.path.insert(0, AUTHORS_CODE)

# 1) Point the authors' config at our folders before any util module is imported.
from config import config  # noqa: E402
config.dir.project_base_dir = AUTHORS_CODE
config.dir.storage_root_dir = MODELS          # GLoVe/glove.6B.50d.txt lives here

# 2) Stub Sherlock, which needs TensorFlow 1.15 (not available on Apple Silicon).
sys.modules["util.sherlock_utils"] = types.ModuleType("util.sherlock_utils")

# 3) Doduo hard-codes the Hugging Face name "bert-base-uncased". Map it to the local
#    copy in models/bert-base-uncased, and build the classifier from its config only:
#    Doduo then loads its own fine-tuned weights (model/sato0_...pt) over all layers.
BERT_DIR = os.path.join(MODELS, "bert-base-uncased")
sys.path.insert(0, os.path.join(AUTHORS_CODE, "doduo-project"))
import transformers  # noqa: E402
from doduo import model as doduo_model  # noqa: E402

def _local(name):
    return BERT_DIR if name == "bert-base-uncased" else name

for _cls in (transformers.BertTokenizer, transformers.BertConfig):
    _orig = _cls.from_pretrained.__func__
    _cls.from_pretrained = classmethod(lambda cls, name, *a, _o=_orig, **k: _o(cls, _local(name), *a, **k))

def _from_config(cls, name, *args, **kwargs):
    cfg = transformers.BertConfig.from_pretrained(_local(name), **kwargs)
    return cls(cfg)

doduo_model.BertForMultiOutputClassification.from_pretrained = classmethod(_from_config)

# Newer transformers no longer store "position_ids" in BERT checkpoints; drop that one key.
_orig_load = doduo_model.BertForMultiOutputClassification.load_state_dict

def _load_state_dict(self, state_dict, *args, **kwargs):
    state_dict = {k: v for k, v in state_dict.items() if not k.endswith("embeddings.position_ids")}
    return _orig_load(self, state_dict, *args, **kwargs)

doduo_model.BertForMultiOutputClassification.load_state_dict = _load_state_dict

from util import utils, sbert_utils, doduo_utils  # noqa: E402
from check import embed_check, sbert_check, pattern_check, validator_check, pyfunc_check, doduo_check  # noqa: E402

# 4) Cache Doduo predictions per value on disk: scoring is slow (one BERT pass per
#    value), and the cache lets long runs resume after an interruption.
import pickle  # noqa: E402
DODUO_CACHE = os.path.join(MODELS, "doduo_scores", "value_cache.pkl")
_doduo_cache, _doduo_new = {}, 0
if os.path.exists(DODUO_CACHE):
    with open(DODUO_CACHE, "rb") as _f:
        _doduo_cache = pickle.load(_f)
_doduo_predict = doduo_utils.predict


def save_doduo_cache():
    os.makedirs(os.path.dirname(DODUO_CACHE), exist_ok=True)
    with open(DODUO_CACHE + ".part", "wb") as f:
        pickle.dump(_doduo_cache, f)
    os.replace(DODUO_CACHE + ".part", DODUO_CACHE)


def _cached_predict(dist_val, model=None):
    global _doduo_new
    key = tuple(dist_val)
    if key not in _doduo_cache:
        _doduo_cache[key] = _doduo_predict(dist_val, model=model)
        _doduo_new += 1
        if _doduo_new % 25 == 0:
            save_doduo_cache()
    return _doduo_cache[key]


doduo_utils.predict = _cached_predict

# 5) Load Sentence-BERT from the local copy (no internet needed).
from sentence_transformers import SentenceTransformer  # noqa: E402
sbert_utils.tried_load_sbert_dict = True
sbert_utils.model = SentenceTransformer(SBERT_MODEL, device="cpu")


def load_rules(sdc_file):
    """Return (all_rules, supported_rules) from a released SDC file."""
    rule_df = pd.read_csv(sdc_file, sep="\t")
    rules = rule_df["SDC"].apply(ast.literal_eval).to_list()
    supported = [r for r in rules if r[0][0] in SUPPORTED_TYPES and r[1][0] in SUPPORTED_TYPES]
    return rules, supported


def columns_from_table(table: pd.DataFrame) -> pd.DataFrame:
    """Turn a table into the authors' format: one row per column, distinct values."""
    rows = []
    for col in table.columns:
        vals = [str(v) for v in table[col].tolist() if pd.notna(v)]
        rows.append({"header": col, "dist_val": list(dict.fromkeys(vals))})
    return pd.DataFrame(rows)


def match(df: pd.DataFrame, rules, n_proc: int = 2):
    """Evaluate the pre-conditions of all rules on all columns.
    Returns (matching, sbert_emb, doduo_scores); matching maps a pre-condition
    to the indexes of the columns where it holds."""
    sbert_emb = None
    if any(r[0][0] == "sbert" for r in rules):
        sbert_emb = sbert_utils.dist_val_embeddings_parallel(df, n_proc=n_proc)
    doduo_scores = None
    if any(r[0][0] == "doduo" for r in rules):
        doduo_scores = df["dist_val"].apply(
            lambda vals: doduo_utils.predict_multi_row(pd.DataFrame({"dist_val": [[v] for v in vals]})))
        save_doduo_cache()
    pre_list = list(set(r[0] for r in rules))
    matching = utils.build_matching_idx_dict_from_pre_list_parallel(
        df, pre_list, n_proc=n_proc, sbert_dist_val_embeddings=sbert_emb, doduo_dist_val_scores=doduo_scores)

    return matching, sbert_emb, doduo_scores


def applicable_rules(matching, rules, col_idx):
    """Rules whose pre-condition holds on column col_idx (the column is in their domain)."""
    return [r for r in rules if col_idx in matching.get(tuple(r[0]), [])]


def detect(df: pd.DataFrame, rules, n_proc: int = 2, keep_all: bool = False, matched=None) -> pd.DataFrame:
    """Apply SDCs to columns in the authors' format (columns: header, dist_val).
    Returns one row per (column, flagged value) with the highest confidence,
    following online_detect.py."""
    matching, sbert_emb, doduo_scores = matched if matched is not None else match(df, rules, n_proc)
    results = []
    by_type = lambda t: [r for r in rules if r[1][0] == t]
    if by_type("doduo"):
        results += doduo_check.doduo_all_outliers_parallel(df, matching, by_type("doduo"), n_proc=n_proc,
                                                           doduo_dist_val_scores=doduo_scores)
    if by_type("embed"):
        results += embed_check.embed_all_outliers_parallel(df, matching, by_type("embed"), n_proc=n_proc)
    if by_type("sbert"):
        results += sbert_check.sbert_all_outliers_parallel(df, matching, by_type("sbert"), n_proc=n_proc,
                                                           sbert_dist_val_embeddings=sbert_emb)
    if by_type("pattern"):
        results += pattern_check.pattern_all_outliers(df, matching, by_type("pattern"))
    if by_type("pyfunc"):
        results += pyfunc_check.pyfunc_all_outliers(df, matching, by_type("pyfunc"))
    if by_type("validator"):
        results += validator_check.validator_all_outliers(df, matching, by_type("validator"))

    frames = [r for r in results if len(r) > 0]
    if not frames:
        return pd.DataFrame(columns=["col_idx", "header", "outlier", "conf", "SDC"])
    res = pd.concat(frames)
    res["col_idx"] = res.index
    res = res.explode("outlier")            # a rule can flag several values in one column
    res["conf"] = 1 - res["conf"]            # same conversion as online_detect.py
    res = res.sort_values("conf", ascending=False).rename(columns={"rule": "SDC"})
    if not keep_all:                         # one row per flagged value, as online_detect.py
        res = res.drop_duplicates(subset=["col_idx", "outlier"], keep="first")
    return res[["col_idx", "header", "outlier", "conf", "SDC"]].reset_index(drop=True)
