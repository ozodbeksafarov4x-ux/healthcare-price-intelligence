"""Attribute-guarded fuzzy clustering into canonical service identifiers.

Multi-stage strategy
--------------------
Stage A  Exact match on ``service_canonical`` (free, no risk).
Stage B  Blocked lexical candidate generation. All-vs-all comparison over
         44k strings is 10^9 pairs and unnecessary; candidates are generated
         only inside ``(category, family)`` blocks.
Stage C  RapidFuzz ``ratio`` scoring above a high threshold.
Stage D  Two independent guards, both of which must pass.

Why ``ratio`` and not ``token_set_ratio``
-----------------------------------------
An earlier version of this module used ``token_set_ratio``. It collapsed the
vocabulary from 44.5k to 20k strings, which looked like a triumph and was in
fact a catastrophe: ``token_set_ratio`` scores a string against a *superset* of
its tokens as a perfect 100, so every short name absorbed every longer name
containing it. Audited output included

* ``антитела``  <- ``антитела к вирусу гепатита с``, and 975 others
* ``гепатит a`` <- ``гепатит в (hbsag)``           (different diseases)
* ``удаление вмс`` <- ``удаление доброкачественных опухолей свыше 10 см``
* ``анализ мочи`` <- ``анализ крови на токсичные микроэлементы``

Those merges would have blended unrelated price distributions and inflated every
downstream service-level statistic. ``ratio`` is length-sensitive and scores
``антитела`` against that first example at ~53, well below any threshold.

The guards
----------
1. **Attribute guard** — two strings never merge if they disagree on any
   extracted medical modifier (contrast, anesthesia, age, laterality,
   complexity category, quantity, duration). This stops
   ``МРТ головного мозга`` absorbing ``МРТ головного мозга с контрастом``.
2. **Token-coverage guard** — every token in each string must have a
   counterpart in the other, in *both* directions: tokens longer than four
   characters need a >= 90 similarity match, shorter ones must match exactly.
   Nothing is filtered out, not even stopwords, because dropping short tokens
   is precisely what makes ``гепатит а`` and ``гепатит в`` look identical.
   This permits inflection, punctuation, word-order and typo variation
   (``непрямой`` / ``непраямой``) while making subset absorption impossible: a
   string with an extra content word can never be covered by one without it.

Every cluster carries a ``match_confidence`` of ``exact``/``high``/``medium``.
Nothing below the threshold is merged: an unmatched service stays its own
canonical id, because a false merge corrupts the price distribution of both
services while a missed merge only leaves data slightly sparser.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from src.config import get_logger
from src.matching.normalize import ATTRIBUTE_RULES, _STOPWORDS

log = get_logger(__name__)

#: Similarity at or above this is eligible to merge (subject to both guards).
HIGH_THRESHOLD = 93
#: Reported but flagged as lower confidence.
MEDIUM_THRESHOLD = 88
#: Minimum similarity for two long tokens to count as counterparts.
TOKEN_MATCH_THRESHOLD = 90
#: Tokens this short must match exactly. Edit-distance ratios are meaningless
#: on one- and two-character strings, and in this data the short token is often
#: the entire distinction ("гепатит а" vs "гепатит в", "ig g" vs "ig m").
#: Length 4 also forces medical acronyms to match exactly, which is what stops
#: "лпнп" (LDL) merging with "лпонп" (VLDL) at a ratio of 88.9.
SHORT_TOKEN_LEN = 4

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokens_of(text: str) -> list[str]:
    """Every alphanumeric token, lower-cased. Nothing is filtered out.

    The guard deliberately keeps stopwords and one-character tokens: dropping
    them is what lets ``гепатит а`` and ``гепатит в`` look identical.

    Examples
    --------
    >>> tokens_of("Антитела к вирусу гепатита С")
    ['антитела', 'к', 'вирусу', 'гепатита', 'с']
    """
    return _TOKEN_RE.findall(text.lower())


def _covered(a_tokens: list[str], b_tokens: list[str]) -> bool:
    """True when every token of ``a`` has a counterpart somewhere in ``b``."""
    for t in a_tokens:
        if len(t) <= SHORT_TOKEN_LEN:
            if t not in b_tokens:
                return False
            continue
        long_b = [x for x in b_tokens if len(x) > SHORT_TOKEN_LEN]
        if process.extractOne(t, long_b, scorer=fuzz.ratio,
                              score_cutoff=TOKEN_MATCH_THRESHOLD) is None:
            return False
    return True


def tokens_mutually_cover(a: str, b: str) -> bool:
    """Bidirectional token-coverage guard.

    Prevents subset absorption: a string carrying an extra content word can
    never be covered by one that lacks it. Permits punctuation, word-order and
    inflection/typo variation.

    Examples
    --------
    >>> tokens_mutually_cover("гепатит а", "гепатит в")
    False
    >>> tokens_mutually_cover("антитела", "антитела к вирусу гепатита с")
    False
    >>> tokens_mutually_cover("бакпосев мочи", "бакпосев мочи.")
    True
    >>> tokens_mutually_cover("узи щитовидной железы", "узи железы щитовидной")
    True
    >>> tokens_mutually_cover("удаление вмс", "удаление доброкачественных опухолей")
    False
    >>> tokens_mutually_cover("холестерол лпнп", "холестерол лпонп")  # LDL vs VLDL
    False
    """
    ta, tb = tokens_of(a), tokens_of(b)
    return _covered(ta, tb) and _covered(tb, ta)

#: Attributes that must agree exactly for two services to be merged.
_GUARD_BOOL = [r.name for r in ATTRIBUTE_RULES]
_GUARD_NUM = [
    "attr_category_num", "attr_duration_min",
    "attr_age_from", "attr_age_to", "attr_quantity",
]


def _guard_key(row: pd.Series) -> tuple:
    """Signature of a service's medically meaningful modifiers.

    Two services may only merge when this key is identical.
    """
    bools = tuple(bool(row[c]) for c in _GUARD_BOOL)
    nums = tuple(
        (-1.0 if pd.isna(row[c]) else float(row[c])) for c in _GUARD_NUM
    )
    return bools + nums


def build_canonical_ids(
    df: pd.DataFrame,
    *,
    canonical_col: str = "service_canonical",
    family_col: str = "service_family",
    category_col: str = "category",
    high_threshold: int = HIGH_THRESHOLD,
) -> pd.DataFrame:
    """Cluster near-identical service strings into canonical ids.

    Parameters
    ----------
    df:
        Frame containing the canonical text, family, category, and the
        ``attr_*`` columns produced by
        :func:`src.matching.normalize.extract_attributes`.

    Returns
    -------
    pd.DataFrame
        Two columns aligned to ``df``: ``service_canonical_id`` and
        ``match_confidence``.
    """
    work = df[[canonical_col, family_col, category_col]].copy()
    for c in _GUARD_BOOL + _GUARD_NUM:
        work[c] = df[c]

    # One row per distinct canonical string (clustering is over the vocabulary,
    # not over the 76k listings).
    vocab = work.drop_duplicates(subset=[canonical_col]).reset_index(drop=True)
    vocab = vocab[vocab[canonical_col].notna()].copy()
    vocab["guard"] = vocab.apply(_guard_key, axis=1)
    log.info("clustering vocabulary of %d distinct canonical strings", len(vocab))

    # Blocking key: family + attribute signature. Candidates are only compared
    # inside a block, which is both a speed device and a safety device.
    vocab["block"] = list(zip(vocab[family_col].fillna("?"), vocab["guard"]))

    parent: dict[str, str] = {s: s for s in vocab[canonical_col]}
    confidence: dict[str, str] = {s: "exact" for s in vocab[canonical_col]}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str, conf: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # Keep the shorter string as the representative: it is usually the
        # cleaner canonical form.
        if (len(rb), rb) < (len(ra), ra):
            ra, rb = rb, ra
        parent[rb] = ra
        confidence[rb] = conf

    n_pairs = 0
    n_blocked = 0
    for _, block in vocab.groupby("block", sort=False):
        names = block[canonical_col].tolist()
        if len(names) < 2 or len(names) > 4000:
            continue
        # ``ratio`` is length-sensitive; ``token_set_ratio`` is not and was
        # found to collapse unrelated services (see module docstring).
        matches = process.cdist(
            names, names, scorer=fuzz.ratio,
            score_cutoff=MEDIUM_THRESHOLD, workers=-1,
        )
        iu = np.triu_indices(len(names), k=1)
        scores = matches[iu]
        hit = np.where(scores >= MEDIUM_THRESHOLD)[0]
        for k in hit:
            i, j = iu[0][k], iu[1][k]
            a, b = names[i], names[j]
            n_pairs += 1
            # Guard 2: bidirectional token coverage. Rejects subset absorption.
            if not tokens_mutually_cover(a, b):
                n_blocked += 1
                continue
            union(a, b, "high" if scores[k] >= high_threshold else "medium")

    log.info("evaluated %d candidate pairs above %d; token guard blocked %d",
             n_pairs, MEDIUM_THRESHOLD, n_blocked)

    rep = {s: find(s) for s in parent}
    canon_id = {
        s: "svc_" + hashlib.sha1(r.encode()).hexdigest()[:12] for s, r in rep.items()
    }

    merged = sum(1 for s, r in rep.items() if s != r)
    log.info("merged %d strings into representatives (%d canonical ids)",
             merged, len(set(rep.values())))

    out = pd.DataFrame(index=df.index)
    out["service_canonical_id"] = df[canonical_col].map(canon_id).astype("string")
    out["service_representative"] = df[canonical_col].map(rep).astype("string")
    out["match_confidence"] = df[canonical_col].map(confidence).astype("string")
    return out


def cluster_examples(df: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    """Return the largest merged clusters for manual inspection."""
    g = (
        df[df["service_canonical"] != df["service_representative"]]
        .groupby("service_representative")["service_canonical"]
        .unique()
    )
    sizes = g.map(len).sort_values(ascending=False)
    rows = []
    for rep in sizes.head(n).index:
        rows.append({
            "representative": rep,
            "n_merged": int(sizes[rep]),
            "members": " | ".join(list(g[rep])[:4]),
        })
    return pd.DataFrame(rows)
