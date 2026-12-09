"""Which rows an experiment contains.

Every ablation is the method's configuration (the `base` variant) with exactly
one thing changed, so each row answers one question.
"""
from dataclasses import replace

from .fast import SINGLES, Variant

# Stage 1 (validation only): which signals carry information at all.
DIAGNOSE = (
    Variant("static", memory="train"),
    Variant("static-random", key="random", memory="train"),
    Variant("oos", memory="oos"),
    Variant("stream"),
    Variant("stream-random", key="random"),
    Variant("stepwise", stepwise=True),
    Variant("key-forecast", key="forecast"),
    Variant("key-diagonal", key="diagonal"),
    Variant("key-input+diagonal", key="input+diagonal"),
    Variant("key-oracle", key="oracle"),
    Variant("post-ridge", value="post-ridge"),
)
DIAGNOSE_SINGLES = SINGLES


def main(base):
    """The headline table: the method next to its closest controls."""
    rows = [base,
            replace(base, name="static", memory="train"),
            replace(base, name="random", key="random")]
    return _unique(rows), ("ridge",)


def ablation(base, cycle):
    """One-factor-at-a-time ablations around `base`.

    Groups (the prefix of each name):
      mem-     where the memory comes from, and how much of it is kept
      random   retrieval replaced by uniform draws from the same memory
      key-     what two situations are compared on
      value-   what a memory record stores
      scaled / unscaled   the rescaling between record and query switched on / off
      stepwise records are used lead by lead as they are revealed (only H > L)
      tie-     which of several equally near records is used
      weight-  how the correction is weighted
      +ridge   combined with the error-feedback baseline
    """
    rows = [
        base,
        replace(base, name="mem-train", memory="train"),
        replace(base, name="mem-val", memory="val"),
        replace(base, name="mem-trainval", memory="trainval"),
        replace(base, name="mem-oos", memory="oos"),
        replace(base, name="mem-all", memory="all"),
        replace(base, name="mem-recent-7-cycles", window=7 * cycle),
        replace(base, name="mem-recent-28-cycles", window=28 * cycle),
        replace(base, name="random", key="random"),
        replace(base, name="mem-train-random", key="random", memory="train"),
        replace(base, name="key-input", key="input"),
        replace(base, name="key-input-raw", key="input-raw"),
        replace(base, name="key-forecast", key="forecast"),
        replace(base, name="key-diagonal", key="diagonal"),
        replace(base, name="key-input+diagonal", key="input+diagonal"),
        replace(base, name="value-future", value="future"),
        replace(base, name="unscaled" if base.scaled else "scaled", scaled=not base.scaled),
        replace(base, name="stepwise", stepwise=not base.stepwise),
        replace(base, name="tie-latest", latest=not base.latest),
        replace(base, name="weight-one", weight="one"),
        replace(base, name="weight-lead", weight="lead"),
        replace(base, name="weight-closed", weight="closed"),
        replace(base, name=base.name + "+ridge", stack=True),
        replace(base, name="post-ridge+ridge", value="post-ridge", stack=True),
    ]
    return _unique(rows), ("ridge", "ridge-oos", "diagonal-direct")


def _unique(rows):
    """Drop rows that turn out identical to an earlier one (e.g. the base itself)."""
    seen, kept = set(), []
    for row in rows:
        signature = (row.retrieval(), row.weight, row.stack)
        if signature not in seen:
            seen.add(signature)
            kept.append(row)
    return tuple(kept)
