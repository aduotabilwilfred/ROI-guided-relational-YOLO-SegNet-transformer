"""Assign X-rays to the 70/15/15 split (and to five folds) by a fixed seed.

Near-identical X-rays share a source id and always land in the same part."""

from __future__ import annotations

import random
from collections import defaultdict

N_FOLDS = 5


def group_by_source(records: list[dict]) -> dict[str, list[dict]]:
    """Group image records by source id so copies stay together."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["source_id"]].append(record)
    return groups


def assign_folds(records: list[dict], n_folds: int, seed: int) -> None:
    """Assign each record a fold index, stratified by tumour presence.

    Works at the source-group level: each source is placed in one fold and all
    its images inherit that fold. Sources are stratified into two streams,
    tumour-bearing and background, and each stream is dealt round-robin across
    folds after a seeded shuffle. Round-robin on shuffled, sorted input gives
    near-equal fold sizes and near-equal tumour ratios without depending on the
    dataset being divisible by n_folds.
    """
    rng = random.Random(seed)
    groups = group_by_source(records)

    # A source counts as tumour-bearing if any of its images has a tumour.
    tumour_sources, background_sources = [], []
    for source_id, items in groups.items():
        stream = (
            tumour_sources
            if any(r["has_tumour"] for r in items)
            else background_sources
        )
        stream.append(source_id)

    for stream in (tumour_sources, background_sources):
        stream.sort()  # deterministic starting order
        rng.shuffle(stream)  # then seeded shuffle
        for position, source_id in enumerate(stream):
            fold = position % n_folds
            for record in groups[source_id]:
                record["fold"] = fold


HOLDOUT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def assign_holdout(
    records: list[dict], seed: int, fractions: dict[str, float] | None = None
) -> None:
    """Give each record a "holdout" role (train/val/test) for one final split.

    Whole source groups go to one part, so near-duplicates never straddle
    train and test. Groups are balanced by tumour presence and, when the
    record has one, by centre: each such stream is shuffled, then every group
    goes to the part furthest below its target share.
    """
    fractions = fractions or HOLDOUT_FRACTIONS
    rng = random.Random(seed)
    groups = group_by_source(records)
    streams: dict[tuple, list[str]] = defaultdict(list)
    for source_id, items in groups.items():
        key = (
            any(r["has_tumour"] for r in items),
            min({r.get("center", "") for r in items}),
        )
        streams[key].append(source_id)
    for key in sorted(streams):
        sources = sorted(streams[key])
        rng.shuffle(sources)
        total = sum(len(groups[s]) for s in sources)
        given = {part: 0 for part in fractions}
        for source_id in sources:
            part = max(
                fractions, key=lambda p: (fractions[p] * total - given[p]) / total
            )
            given[part] += len(groups[source_id])
            for record in groups[source_id]:
                record["holdout"] = part


def cv_roles(fold: int, n_folds: int = N_FOLDS) -> dict[int, str]:
    """Map every fold index to its role for one CV iteration.

    For iteration `fold`, that subset is the test set, the next one (mod
    n_folds) is validation, and the remaining three are training. Rotating
    `fold` from 0 to n_folds-1 makes each subset the test set exactly once.
    """
    test = fold
    val = (fold + 1) % n_folds
    roles = {}
    for i in range(n_folds):
        if i == test:
            roles[i] = "test"
        elif i == val:
            roles[i] = "val"
        else:
            roles[i] = "train"
    return roles


def fold_summary(records: list[dict], n_folds: int) -> list[dict]:
    """Per-fold image count, tumour count, and tumour fraction."""
    summary = []
    for fold in range(n_folds):
        in_fold = [r for r in records if r["fold"] == fold]
        tumour = sum(1 for r in in_fold if r["has_tumour"])
        total = len(in_fold)
        summary.append(
            {
                "fold": fold,
                "images": total,
                "tumour": tumour,
                "background": total - tumour,
                "tumour_fraction": tumour / total if total else 0.0,
            }
        )
    return summary
