"""Out-of-sample check on a tiny synthetic example with a known answer."""

from datetime import date

import numpy as np
import polars as pl

from pitlab.oos import oos_points, oos_summary, pick_cutoffs, sharpe


def _month_ends(n: int) -> list[date]:
    out, y, m = [], 2000, 1
    for _ in range(n):
        out.append(date(y, m, 28))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def test_sharpe_basic():
    assert sharpe(np.zeros(5)) is None  # too short
    r = np.array([0.01, 0.02] * 12)
    assert sharpe(r) > 0


def test_pick_cutoffs_are_year_ends_with_room_each_side():
    ds = _month_ends(240)
    cuts = pick_cutoffs(ds)
    assert cuts and all(c.month == 12 for c in cuts)
    for c in cuts:
        assert sum(d <= c for d in ds) >= 36 and sum(d > c for d in ds) >= 36


def test_naive_arm_overstates_more_than_pit():
    """Arm A gets a look-ahead boost before the cutoff only; C is honest throughout."""
    rng = np.random.default_rng(0)
    ds = _month_ends(240)
    cut = date(2009, 12, 31)
    rows = []
    for s in range(6):
        edge = 0.002 * s
        base = rng.normal(edge, 0.03, len(ds))
        for arm, boost in [("A", 0.02), ("B", 0.0), ("C", 0.0)]:
            r = base + np.array([boost if d <= cut else 0.0 for d in ds])
            rows += [
                {"arm": arm, "signal": f"s{s}", "date": d, "weighting": "EW", "ret_ls": x}
                for d, x in zip(ds, r, strict=True)
            ]
    pr = pl.DataFrame(rows)
    summ = oos_summary(oos_points(pr, [cut], skip=set()))
    err = {r["arm"]: r["abs_error"] for r in summ.iter_rows(named=True)}
    over = {r["arm"]: r["overstatement"] for r in summ.iter_rows(named=True)}
    assert err["A"] > err["C"]
    assert over["A"] > over["C"]
