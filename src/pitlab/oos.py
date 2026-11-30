"""Out-of-sample check: which backtest best predicts what a signal earns afterwards?

Split the history at a cutoff date. Before it, each arm (A naive, B timing-fixed, C true
point-in-time) gives an in-sample backtest Sharpe ratio. After it, we measure what the signal
actually earned with arm C, because a live strategy can only ever see point-in-time data.
A backtest is useful if its in-sample number is close to that later number.

This uses the stored monthly long-short returns, so it needs no new data. "Out-of-sample"
here means a later, held-out period of real market data, not money actually traded.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

ARMS = ("A", "B", "C")
MIN_MONTHS = 36  # each side of a cutoff needs at least 3 years of returns


def sharpe(r: np.ndarray) -> float | None:
    """Annualised Sharpe ratio of monthly returns (None if too short or flat)."""
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 12 or r.std(ddof=1) == 0:
        return None
    return float(r.mean() / r.std(ddof=1) * np.sqrt(12))


def pick_cutoffs(dates: list[date], fractions: tuple[float, ...] = (0.35, 0.5, 0.65)) -> list[date]:
    """Year-end cutoffs at roughly these fractions of the sample, with enough months each side."""
    ds = sorted(set(dates))
    ends = [d for d in ds if d.month == 12]
    out: list[date] = []
    for f in fractions:
        target = ds[int(f * (len(ds) - 1))]
        ok = [
            d
            for d in ends
            if sum(x <= d for x in ds) >= MIN_MONTHS and sum(x > d for x in ds) >= MIN_MONTHS
        ]
        if not ok:
            continue
        best = min(ok, key=lambda d: abs((d - target).days))
        if best not in out:
            out.append(best)
    return sorted(out)


def oos_points(pr: pl.DataFrame, cutoffs: list[date], skip: set[str]) -> pl.DataFrame:
    """One row per (cutoff, weighting, signal): in-sample Sharpe per arm and the later C Sharpe."""
    pr = pr.drop_nulls("ret_ls")
    rows = []
    for cut in cutoffs:
        for (w, sig), g in pr.group_by(["weighting", "signal"], maintain_order=True):
            if sig in skip:
                continue
            after = g.filter((pl.col("arm") == "C") & (pl.col("date") > cut)).sort("date")
            row = {"cutoff": cut, "weighting": w, "signal": sig}
            row["oos"] = sharpe(after["ret_ls"].to_numpy())
            for a in ARMS:
                before = g.filter((pl.col("arm") == a) & (pl.col("date") <= cut))
                row[a] = sharpe(before["ret_ls"].to_numpy())
            rows.append(row)
    return pl.DataFrame(rows).drop_nulls()


def oos_summary(points: pl.DataFrame) -> pl.DataFrame:
    """Per (cutoff, weighting, arm): how far in-sample was from what came after."""
    rows = []
    for (cut, w), g in points.group_by(["cutoff", "weighting"], maintain_order=True):
        later = g["oos"].to_numpy()
        for a in ARMS:
            ins = g[a].to_numpy()
            gap = ins - later
            corr = float(np.corrcoef(ins, later)[0, 1]) if len(ins) > 2 else None
            rows.append(
                {
                    "cutoff": cut,
                    "weighting": w,
                    "arm": a,
                    "n_signals": len(ins),
                    "in_sample": float(ins.mean()),
                    "later": float(later.mean()),
                    "overstatement": float(gap.mean()),  # > 0: the backtest promised too much
                    "abs_error": float(np.abs(gap).mean()),
                    "corr": corr,  # does the backtest rank signals the way they later performed?
                }
            )
    return pl.DataFrame(rows).sort(["cutoff", "weighting", "arm"])
