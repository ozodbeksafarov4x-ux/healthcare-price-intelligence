"""Leakage-resistant train/test splitting.

Four evaluation regimes, each answering a different real-world question. The
*model* stays the same across them; the split is what defines the scenario.

``random``
    Baseline only. Deliberately leaky: the same clinic and the same service
    appear on both sides, and the 732 repeat listings can straddle the split.
    Reported so that the optimism of a naive evaluation is visible and
    quantified rather than hidden.

``group_service``  (Scenario C — new / rare service)
    Grouped by ``service_canonical_id``. No service string seen in training
    appears in test, so the model must price from text, family and context.

``group_clinic``   (Scenario A — known service, unseen clinic)
    Grouped by ``clinic``. Every test clinic is absent from training, so the
    model must price from comparable market observations rather than from a
    memorised clinic level.

``group_both``     (strictest)
    Doubly disjoint: test rows share neither their clinic nor their service
    with any training row. This is the honest upper bound on difficulty.

Repeat listings
---------------
The 732 duplicated ``(clinic, service)`` listings and the 383 conflicting-price
pairs are never split apart under any grouped regime, because both grouping
keys (service and clinic) keep them on the same side by construction. They are
retained, not deduplicated: silently choosing one price of a conflicting pair
would fabricate a resolution the source does not support. Their effect is
instead measured — see :func:`leakage_audit`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, get_logger

log = get_logger(__name__)

SERVICE_KEY = "service_canonical_id"
CLINIC_KEY = "clinic"


@dataclass(frozen=True)
class Split:
    """One train/test index pair with provenance."""

    name: str
    scenario: str
    train_idx: np.ndarray
    test_idx: np.ndarray

    def __len__(self) -> int:
        return len(self.test_idx)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def random_split(
    df: pd.DataFrame, *, test_size: float = 0.2, seed: int = RANDOM_SEED
) -> Split:
    """Naive row-level split. Leaky by design; baseline reference only."""
    rng = _rng(seed)
    idx = rng.permutation(len(df))
    cut = int(len(df) * (1 - test_size))
    return Split("random", "baseline_leaky", idx[:cut], idx[cut:])


def _group_split(
    df: pd.DataFrame, key: str, *, test_size: float, seed: int, name: str, scenario: str
) -> Split:
    rng = _rng(seed)
    groups = df[key].astype("string").fillna("__na__").to_numpy()
    uniq = pd.unique(groups)
    rng.shuffle(uniq)

    # Choose whole groups until the target test fraction is reached, so the
    # split boundary never runs through a group.
    sizes = pd.Series(groups).value_counts()
    target = len(df) * test_size
    chosen, total = [], 0
    for g in uniq:
        if total >= target:
            break
        chosen.append(g)
        total += sizes[g]
    test_groups = set(chosen)

    mask = np.fromiter((g in test_groups for g in groups), dtype=bool, count=len(groups))
    return Split(name, scenario, np.where(~mask)[0], np.where(mask)[0])


def group_service_split(
    df: pd.DataFrame, *, test_size: float = 0.2, seed: int = RANDOM_SEED
) -> Split:
    """Unseen-service split (Scenario C)."""
    return _group_split(df, SERVICE_KEY, test_size=test_size, seed=seed,
                        name="group_service", scenario="unseen_service")


def group_clinic_split(
    df: pd.DataFrame, *, test_size: float = 0.2, seed: int = RANDOM_SEED
) -> Split:
    """Unseen-clinic split (Scenario A)."""
    return _group_split(df, CLINIC_KEY, test_size=test_size, seed=seed,
                        name="group_clinic", scenario="unseen_clinic")


def group_both_split(
    df: pd.DataFrame, *, test_size: float = 0.25, seed: int = RANDOM_SEED
) -> Split:
    """Doubly-disjoint split: neither the clinic nor the service is shared.

    Test rows must satisfy *both* held-out conditions; training rows must
    satisfy *neither*. Rows that mix a held-out clinic with a training service
    (or vice versa) belong to neither side and are discarded, which is why the
    realised test fraction is smaller than ``test_size``.
    """
    rng = _rng(seed)
    svc = df[SERVICE_KEY].astype("string").fillna("__na__").to_numpy()
    cln = df[CLINIC_KEY].astype("string").fillna("__na__").to_numpy()

    u_svc = pd.unique(svc); rng.shuffle(u_svc)
    u_cln = pd.unique(cln); rng.shuffle(u_cln)
    hold_svc = set(u_svc[: int(len(u_svc) * test_size)])
    hold_cln = set(u_cln[: int(len(u_cln) * test_size)])

    in_s = np.fromiter((s in hold_svc for s in svc), dtype=bool, count=len(svc))
    in_c = np.fromiter((c in hold_cln for c in cln), dtype=bool, count=len(cln))

    test_idx = np.where(in_s & in_c)[0]
    train_idx = np.where(~in_s & ~in_c)[0]
    log.info("group_both: train=%d test=%d discarded=%d",
             len(train_idx), len(test_idx), len(df) - len(train_idx) - len(test_idx))
    return Split("group_both", "unseen_service_and_clinic", train_idx, test_idx)


ALL_SPLITTERS = {
    "random": random_split,
    "group_service": group_service_split,
    "group_clinic": group_clinic_split,
    "group_both": group_both_split,
}


def build_all_splits(df: pd.DataFrame, seed: int = RANDOM_SEED) -> list[Split]:
    """Construct every evaluation regime for a frame."""
    return [fn(df, seed=seed) for fn in ALL_SPLITTERS.values()]


# --------------------------------------------------------------------------- #
# Leakage auditing
# --------------------------------------------------------------------------- #


def leakage_audit(df: pd.DataFrame, split: Split) -> dict:
    """Quantify what, if anything, is shared between the two sides of a split.

    This is run for every reported result. A grouped split that shows non-zero
    overlap on its own grouping key is a bug, and the assertion in
    :func:`assert_no_leakage` will catch it.
    """
    tr, te = df.iloc[split.train_idx], df.iloc[split.test_idx]
    tr_svc, te_svc = set(tr[SERVICE_KEY].dropna()), set(te[SERVICE_KEY].dropna())
    tr_cln, te_cln = set(tr[CLINIC_KEY].dropna()), set(te[CLINIC_KEY].dropna())

    pair = lambda d: set(zip(d[CLINIC_KEY], d[SERVICE_KEY]))
    return {
        "split": split.name,
        "scenario": split.scenario,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "test_fraction": round(len(te) / max(len(tr) + len(te), 1), 4),
        "shared_services": len(tr_svc & te_svc),
        "shared_clinics": len(tr_cln & te_cln),
        "shared_clinic_service_pairs": len(pair(tr) & pair(te)),
        "pct_test_services_unseen": round(
            100 * len(te_svc - tr_svc) / max(len(te_svc), 1), 2),
        "pct_test_clinics_unseen": round(
            100 * len(te_cln - tr_cln) / max(len(te_cln), 1), 2),
    }


def assert_no_leakage(df: pd.DataFrame, split: Split) -> None:
    """Fail loudly if a grouped split does not deliver the disjointness it claims."""
    a = leakage_audit(df, split)
    if split.name in ("group_service", "group_both"):
        assert a["shared_services"] == 0, f"{split.name} leaked services: {a}"
    if split.name in ("group_clinic", "group_both"):
        assert a["shared_clinics"] == 0, f"{split.name} leaked clinics: {a}"
    if split.name != "random":
        assert a["shared_clinic_service_pairs"] == 0, \
            f"{split.name} leaked clinic-service pairs: {a}"
