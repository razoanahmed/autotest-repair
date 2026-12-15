"""SDC-guided repair of values flagged by Auto-Test, plus two baselines.

Idea: the Semantic-Domain Constraint that flagged a value also tells us what a
valid value of that column looks like. We generate candidate replacements, keep
only the ones the same constraint accepts, rank them by how close they are to
the erroneous value, and abstain when nothing close enough passes.
"""
import re
from functools import lru_cache

import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import OSA

import autotest_bridge as ab
from util import embedding_utils, sbert_utils, doduo_utils
from check import pyfunc_check, validator_check

TOKEN_RE = re.compile(r"[a-z]+")


# ---------------------------------------------------------------- vocabulary
class Vocabulary:
    """GloVe-6B vocabulary; its order is word frequency, used as a prior."""

    def __init__(self, path, max_words=200_000):
        self.words = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_words:
                    break
                w = line.split(" ", 1)[0]
                if w.isalpha():
                    self.words.append(w)
        self.rank = {w: i for i, w in enumerate(self.words)}

    def __contains__(self, w):
        return w in self.rank

    @lru_cache(maxsize=50_000)
    def near(self, token, max_dist, limit=5):
        """Vocabulary words within max_dist edits of token, most frequent first.
        Edits are counted with optimal string alignment (OSA): swapping two
        neighbouring letters is one edit, as in most typing errors."""
        hits = process.extract(token, self.words, scorer=OSA.distance,
                               score_cutoff=max_dist, limit=50)
        hits = [h for h in hits if h[0] != token]
        hits = sorted(hits, key=lambda h: (h[1], self.rank[h[0]]))
        return tuple((h[0], h[1]) for h in hits[:limit])

    def suspicious(self, token, ratio=10):
        """A token looks like a typo if it is not a known word, or if a known word
        at least `ratio` times more frequent is within the edit limit
        (common misspellings such as "febuary" do appear in large vocabularies)."""
        if token not in self.rank:
            return True
        r = self.rank[token]
        return any(self.rank[w] * ratio < r for w, _ in self.near(token, max_token_edits(token)))


def max_token_edits(token):
    """About 30% of the token length: 1 edit up to 4 letters, 2 up to 9, then 3."""
    return 1 if len(token) <= 4 else (2 if len(token) <= 9 else 3)


# ------------------------------------------------------- candidate generation
def normalise(v):
    return re.sub(r"[^a-z0-9]", "", v.lower())


def typo_like(error, vocab):
    return any(vocab.suspicious(t) for t in TOKEN_RE.findall(error.lower()) if len(t) >= 3)


def column_candidates(error, column_values, vocab, max_rel=0.34):
    """Other values of the same column that are close to the error. If the error
    contains no suspicious token it is not a typo (e.g. a placeholder or a short
    code made of valid words or digits), so only a format fix is allowed: a value
    that is identical once case, spaces and punctuation are ignored."""
    typo = typo_like(error, vocab)
    out = []
    for v in column_values:
        if v == error:
            continue
        d = OSA.distance(error, v)
        if typo:
            if d <= max(1, int(max_rel * max(len(error), len(v)))):
                out.append((v, d, "column"))
        elif normalise(v) == normalise(error) and normalise(v):
            out.append((v, d, "column"))
    return out


def dictionary_candidates(error, vocab, per_token=3, max_variants=25):
    """Replace out-of-vocabulary tokens with close, frequent dictionary words."""
    spans = [(m.start(), m.end(), m.group()) for m in TOKEN_RE.finditer(error.lower())]
    fixable = [(s, e, t) for s, e, t in spans if len(t) >= 3 and vocab.suspicious(t)]
    if not fixable:
        return []
    variants = [(error, 0)]
    for s, e, t in reversed(fixable):          # right to left keeps offsets valid
        options = vocab.near(t, max_token_edits(t), limit=per_token)
        if not options:
            return []                          # one unfixable token: no candidate
        variants = [(v[:s] + w + v[e:], d0 + d)
                    for v, d0 in variants for w, d in options][:max_variants]
    return [(v, d, "dictionary") for v, d in variants]


# --------------------------------------------------------------- domain check
class DomainCheck:
    """Does a candidate satisfy the SDC that flagged the error (inside its outer ball)?"""

    def __init__(self, rule, strict=False):
        self.pre, self.post = rule[0], rule[1]
        self.kind = self.pre[0]
        self.strict = strict      # strict: inside the inner ball, not only the outer ball

    def distance(self, v):
        if self.kind == "embed":
            return embedding_utils.dist_to_ref([v], self.pre[2])[0]
        if self.kind == "sbert":
            return sbert_utils.pairwise_distance(v, self.pre[2])
        return 0.0

    def accepts(self, v):
        k = self.kind
        if k in ("embed", "sbert"):
            limit = self.pre[4] if self.strict else self.post[1]
            return self.distance(v) < limit
        if k == "pattern":
            return re.match(self.pre[3], v) is not None
        if k == "pyfunc":
            return pyfunc_check.get_all_outliers([v], self.post[1]) == []
        if k == "validator":
            return validator_check.get_all_outliers([v], self.post[1]) == []
        if k == "doduo":
            y = doduo_utils.predict_multi_row(pd.DataFrame({"dist_val": [[v]]}))[0][0]
            return float(y[doduo_utils.class_list.index(self.pre[1])]) > self.post[1]
        return True


# ------------------------------------------------------------------ repairers
def rank(cands, vocab, checks=()):
    """Fewest edits first; among equally close candidates, the one closest to the
    SDC domain (mean distance relative to each rule's outer radius); then values
    already in the column; then frequent words; then alphabetical, so that ties
    are broken the same way on every run."""
    def domain_distance(value):
        ds = [c.distance(value) / c.post[1] for c in checks if c.kind in ("embed", "sbert")]
        return sum(ds) / len(ds) if ds else 0.0

    def key(c):
        value, dist, source = c
        freq = sum(vocab.rank.get(t, len(vocab.words)) for t in TOKEN_RE.findall(value))
        return (dist, round(domain_distance(value), 3), 0 if source == "column" else 1, freq, value)
    return sorted(set(cands), key=key)


def repair_sdc(error, column_values, rules, vocab, strict=False):
    """Our method. rules = the SDCs whose domain covers this column (those that flagged
    the value, or else those whose pre-condition holds). Returns (value or None, info)."""
    if not rules:
        return None, "no SDC covers this column"
    checks = [DomainCheck(r, strict) for r in rules]
    if not typo_like(error, vocab) and all(c.accepts(error) for c in checks):
        # The SDCs consider the value valid for this domain (e.g. a real state code in
        # the wrong row). Fixing it needs evidence from other rows: abstain.
        return None, "value is inside the SDC domain"
    cands = column_candidates(error, column_values, vocab) + dictionary_candidates(error, vocab)
    for value, dist, source in rank(cands, vocab, checks):
        if all(c.accepts(value) for c in checks):
            return value, f"{source}, {dist} edit(s), accepted by {len(checks)} SDC(s)"
    return None, "no candidate satisfies the SDC"


def repair_dictionary(error, column_values, vocab):
    """Baseline 1: same candidates and thresholds, no SDC check."""
    cands = column_candidates(error, column_values, vocab) + dictionary_candidates(error, vocab)
    ranked = rank(cands, vocab)
    return (ranked[0][0], "closest candidate") if ranked else (None, "no candidate")


def repair_nearest_in_column(error, column_values):
    """Baseline 2: replace with the closest other value of the column (never abstains)."""
    others = [v for v in column_values if v != error]
    if not others:
        return None, "single-value column"
    best = min(others, key=lambda v: OSA.distance(error, v))
    return best, "nearest value in column"
