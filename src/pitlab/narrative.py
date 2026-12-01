"""Plain-English explanations shared by the dashboard and the offline site.

Everything here is text built from result tables: the experiment write-up (problem,
hypotheses, verdicts), the one-line takeaway under each chart, and the longer "More" notes.
Keeping it in one place means the dashboard and `pitlab site` always say the same thing.

All text is Markdown. Only aggregate statistics are used (per signal / arm / month), never
ticker-level values.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl

from pitlab.signals import SIGNAL_INFO

ARM_NAMES = {"A": "A naive", "B": "B timing-fixed", "C": "C true PIT"}


# ------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------
def is_price(sig: str) -> bool:
    i = SIGNAL_INFO.get(sig)
    return bool(i and i.exposure == "none")


def exposure(sig: str) -> str:
    i = SIGNAL_INFO.get(sig)
    return i.exposure if i else "none"


def sig_note(sig: str) -> str:
    """One-line definition of a signal for the 'More' sections."""
    i = SIGNAL_INFO.get(sig)
    return f"**{sig}** = {i.formula}. {i.idea} Look-ahead exposure: {i.clock1}" if i else ""


def money(v: float) -> str:
    return f"${v:,.0f}" if v >= 100 else f"${v:.2f}"


def _ok(x: Any) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


# ------------------------------------------------------------------------------------------
# headline table (one row per signal)
# ------------------------------------------------------------------------------------------
HEAD_COLS = [
    "mean_ic_A",
    "mean_ic_B",
    "mean_ic_C",
    "t_nw_A",
    "t_nw_B",
    "t_nw_C",
    "timing",
    "revision",
    "total",
    "t_total",
    "sharpe_A",
    "sharpe_B",
    "sharpe_C",
]


def headline(ic_sum: pl.DataFrame, diffs: pl.DataFrame, ps_ew: pl.DataFrame) -> pl.DataFrame:
    """Mean IC and t per arm, bias split, and EW Sharpe per arm; one row per signal.

    ``ic_sum``: arm, signal, mean_ic, t_nw. ``diffs``: signal, effect, mean_diff, t_nw.
    ``ps_ew``: arm, signal, sharpe (equal-weighted).
    """
    head = ic_sum.pivot(on="arm", index="signal", values=["mean_ic", "t_nw"])
    head = head.join(
        diffs.pivot(on="effect", index="signal", values="mean_diff"), on="signal", how="left"
    )
    tt = diffs.filter(pl.col("effect") == "total").select("signal", pl.col("t_nw").alias("t_total"))
    head = head.join(tt, on="signal", how="left")
    head = head.join(
        ps_ew.pivot(on="arm", index="signal", values="sharpe").rename(
            {a: f"sharpe_{a}" for a in "ABC"}
        ),
        on="signal",
        how="left",
    )
    cols = ["signal"] + [c for c in HEAD_COLS if c in head.columns]
    return head.select(cols).sort("total", descending=True, nulls_last=True)


def headline_from_tables(T: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Headline from the saved run tables (full sample)."""
    s = T["ic_summary"].filter(pl.col("slice_type") == "all").drop("slice_type", "slice")
    d = T["effects"].filter(pl.col("slice_type") == "all").drop("slice_type", "slice")
    ps = T["portfolio_summary"].filter(pl.col("weighting") == "EW")
    return headline(s, d, ps)


# ------------------------------------------------------------------------------------------
# chart takeaways (short, always visible)
# ------------------------------------------------------------------------------------------
def take_top_bias(head: pl.DataFrame) -> str:
    if not {"mean_ic_A", "mean_ic_C", "total"} <= set(head.columns):
        return "Mean IC per arm and how much of it is look-ahead."
    fund = head.filter(~pl.col("signal").map_elements(is_price, return_dtype=pl.Boolean))
    fund = fund.drop_nulls("total")
    if not fund.height:
        return "Mean IC per arm and how much of it is look-ahead."
    top = fund.row(0, named=True)
    out = (
        f"**Biggest look-ahead: {top['signal']}.** IC {top['mean_ic_A']:.3f} naive vs "
        f"{top['mean_ic_C']:.3f} true PIT"
    )
    if top["mean_ic_A"] and top["mean_ic_A"] > 0:
        out += f", so ~{top['total'] / top['mean_ic_A']:.0%} of the naive IC was never tradable."
    return out + ("" if out.endswith(".") else ".")


def bias_split(head: pl.DataFrame) -> tuple[float, float]:
    """Sum of positive timing and revision bias across signals."""
    tim = float(head["timing"].drop_nulls().clip(lower_bound=0).sum())
    rev = float(head["revision"].drop_nulls().clip(lower_bound=0).sum())
    return tim, rev


def take_bias_split(head: pl.DataFrame) -> str:
    if not {"timing", "revision"} <= set(head.columns):
        return "Bias in mean IC, split into timing and restatement."
    tim, rev = bias_split(head)
    if tim + rev <= 0:
        return "No signal shows a positive bias."
    if tim >= rev:
        return (
            f"**Timing is {tim / (tim + rev):.0%} of the bias.** Using numbers before they were "
            "filed matters far more than restatements."
        )
    return f"**Restatements are {rev / (tim + rev):.0%} of the bias**, more than timing."


# ------------------------------------------------------------------------------------------
# out-of-sample check (pitlab.oos): text is computed from the numbers so it stays honest
# ------------------------------------------------------------------------------------------
OOS_INTRO = """
A backtest is only useful if it predicts what a strategy will earn *afterwards*. So split the
history at a cutoff date. Before it, each version of the backtest gives a Sharpe ratio (return
per unit of risk). After it, measure what each signal actually earned, using point-in-time data,
because that is all a live strategy ever sees. A good backtest promises roughly what came next.
"""


def _oos_avg(summary: pl.DataFrame, arm: str, col: str) -> float:
    return float(summary.filter(pl.col("arm") == arm)[col].mean())


def take_oos(summary: pl.DataFrame) -> str:
    a_over, c_over = (
        _oos_avg(summary, "A", "overstatement"),
        _oos_avg(summary, "C", "overstatement"),
    )
    a_err, c_err = _oos_avg(summary, "A", "abs_error"), _oos_avg(summary, "C", "abs_error")
    return (
        f"Across all cutoffs and both weightings, the naive backtest (A) promised "
        f"**{a_over:+.2f}** more Sharpe than the signals "
        f"later earned; the true point-in-time backtest (C) promised **{c_over:+.2f}**. Its typical "
        f"miss per signal was {c_err:.2f}, against {a_err:.2f} for the naive one."
    )


def oos_findings_md(summary: pl.DataFrame) -> str:
    cases = summary.select("cutoff", "weighting").unique().height
    piv = {
        col: summary.pivot(on="arm", index=["cutoff", "weighting"], values=col)
        for col in ("abs_error", "corr", "overstatement")
    }
    closer = int((piv["abs_error"]["C"] < piv["abs_error"]["A"]).sum())
    ranks = int((piv["corr"]["C"] > piv["corr"]["A"]).sum())
    ins_a, ins_c = _oos_avg(summary, "A", "in_sample"), _oos_avg(summary, "C", "in_sample")
    weaker = (1 - ins_c / ins_a) * 100 if ins_a else float("nan")
    over = {a: _oos_avg(summary, a, "overstatement") for a in ("A", "B", "C")}
    corr = {a: _oos_avg(summary, a, "corr") for a in ("A", "C")}
    err = {a: _oos_avg(summary, a, "abs_error") for a in ("A", "C")}
    n_sig = int(summary["n_signals"].max())
    return f"""
### What it shows

- **Weaker on paper.** Before the cutoff, the point-in-time backtest's average Sharpe is
  {weaker:.0f}% lower than the naive one's ({ins_c:.2f} against {ins_a:.2f}).
- **Closer to what came next.** Its typical miss per signal was {err["C"]:.2f}, against
  {err["A"]:.2f} for the naive backtest, and it was closer in **{closer} of {cases}** cases
  (cutoff and weighting combinations).
- **Better at ranking the signals.** Its in-sample Sharpe lines up better with what each signal
  later earned (average correlation {corr["C"]:.2f} against {corr["A"]:.2f}), in {ranks} of
  {cases} cases.
- **Most of the gain comes from timing.** Fixing only *when* numbers became available (B) already
  cuts the overpromise from {over["A"]:+.2f} to {over["B"]:+.2f}; also using the first-reported
  numbers instead of later revisions (C) takes it to {over["C"]:+.2f}.

### Limits, stated plainly

- "Out-of-sample" here means a later period of real market data that the backtest did not use,
  not money actually traded.
- {n_sig} fundamental signals. Price-based signals are left out: they have no look-ahead, so all
  three versions agree on them.
- The cutoffs share the same later years, so they are not independent tests, and a Sharpe ratio
  measured over 8 to 18 years is itself noisy. The pattern is consistent, but each number is
  rough.
"""


def take_live(ic_sum: pl.DataFrame) -> str:
    pit = ic_sum.filter(pl.col("arm") == "C").sort("mean_ic", descending=True)
    live = pit.filter(pl.col("t_nw") > 2)["signal"].to_list()
    back = pit.filter(pl.col("t_nw") < -2)["signal"].to_list()
    out = (
        f"**{len(live)} of {pit.height} signals still work in true PIT** (t > 2): "
        f"{', '.join(live) or 'none'}."
    )
    return out + (f" Working backwards: {', '.join(back)}." if back else "")


def take_ic(sig: str, ic_wide: pl.DataFrame) -> str:
    """``ic_wide``: monthly IC with one column per arm."""
    if is_price(sig):
        return f"{sig}: no gap by design (price signal)."
    if not {"A", "C"} <= set(ic_wide.columns):
        return f"{sig}: rolling 12-month IC."
    g = ic_wide.drop_nulls(["A", "C"])
    if not g.height:
        return f"{sig}: rolling 12-month IC."
    beat = float((g["A"] > g["C"]).mean())  # type: ignore[arg-type]
    a, c = float(g["A"].mean()), float(g["C"].mean())  # type: ignore[arg-type]
    return f"{sig}: naive beat true PIT in **{beat:.0%} of months**; average IC {a:.3f} vs {c:.3f}."


def ls_stats(rets: np.ndarray) -> tuple[float, float, float] | None:
    """(annualized Sharpe, end wealth of $1, max drawdown) from monthly returns."""
    r = np.nan_to_num(np.asarray(rets, dtype=float))
    if len(r) < 2 or r.std() == 0:
        return None
    wealth = np.cumprod(1 + r)
    dd = wealth / np.maximum.accumulate(wealth) - 1
    return float(r.mean() / r.std() * np.sqrt(12)), float(wealth[-1]), float(dd.min())


def take_wealth(sig: str, stats: dict[str, tuple[float, float, float] | None]) -> str:
    a, c = stats.get("A"), stats.get("C")
    if not (a and c):
        return f"{sig}: growth of $1."
    return (
        f"{sig}: $1 grows to **{money(a[1])} naive vs {money(c[1])} true PIT**; "
        f"Sharpe {a[0]:.2f} vs {c[0]:.2f}."
    )


def take_drawdown(sig: str, stats: dict[str, tuple[float, float, float] | None]) -> str:
    a, c = stats.get("A"), stats.get("C")
    if not (a and c):
        return f"{sig}: drawdown."
    return f"{sig}: worst drawdown **{a[2]:.0%} naive vs {c[2]:.0%} true PIT**."


def take_lag(title: str, metric: str, sub: pl.DataFrame) -> str:
    """``sub``: lag sweep rows for one signal (base_arm, extra_lag, <metric>)."""
    lags = sorted(sub["extra_lag"].unique().to_list())
    if not lags:
        return f"{title} vs information delay."

    def at(arm: str, lag: int) -> float | None:
        r = sub.filter((pl.col("base_arm") == arm) & (pl.col("extra_lag") == lag))
        return r[metric][0] if r.height else None

    a0, a1, c0, c1 = at("A", lags[0]), at("A", lags[-1]), at("C", lags[0]), at("C", lags[-1])
    if not all(_ok(v) for v in (a0, a1, c0, c1)):
        return f"{title} vs information delay."
    f = ".3f" if metric == "mean_ic" else ".2f"
    return (
        f"{title}: naive {a0:{f}} → {a1:{f}} with +{lags[-1]} days' delay; "
        f"true PIT {c0:{f}} → {c1:{f}}."
    )


def take_rank_corr(avg: pl.DataFrame) -> str:
    """``avg``: signal, rank_corr (fundamental signals only), sorted ascending."""
    if avg.height > 1:
        return (
            f"**Most reshuffled: {avg['signal'][0]}** (avg. rank corr {avg['rank_corr'][0]:.2f}). "
            f"Least: {avg['signal'][-1]} ({avg['rank_corr'][-1]:.2f})."
        )
    if avg.height == 1:
        return f"**{avg['signal'][0]}: avg. rank corr {avg['rank_corr'][0]:.2f}** between the two versions."
    return "Rank agreement between the two versions of each signal."


def take_switch(sw: pl.DataFrame) -> str:
    """``sw``: signal, share_decile_change sorted descending."""
    if not sw.height:
        return "Share of stocks in a different decile."
    return (
        f"**{sw['signal'][0]}: {sw['share_decile_change'][0]:.0%} of stocks sit in a different "
        "decile** in an average month."
    )


def take_slice(sig: str, tot: pl.DataFrame, slice_type: str) -> str:
    """``tot``: slice, mean_diff for the total effect, sorted ascending."""
    if is_price(sig):
        return f"{sig}: price signal, no bias expected in any {slice_type}."
    tot = tot.drop_nulls("mean_diff")
    if tot.height < 2:
        return f"{sig}: bias by {slice_type}."
    return (
        f"{sig}: bias is biggest in **{tot['slice'][-1]}** ({tot['mean_diff'][-1]:.3f} IC) "
        f"and smallest in {tot['slice'][0]} ({tot['mean_diff'][0]:.3f})."
    )


# ------------------------------------------------------------------------------------------
# "More" notes (static; {placeholders} filled by the caller)
# ------------------------------------------------------------------------------------------
MORE = {
    "oos": """
Each dot is one fundamental signal. Across: the Sharpe ratio its backtest showed before the
cutoff. Up: the Sharpe it actually earned after the cutoff, measured with point-in-time data
(the only data a live strategy has). Dots on the dashed line were predicted perfectly; dots to
the right of it promised more than they delivered. The grey bar joins the naive (orange) and
true point-in-time (blue) backtest of the same signal: the length of the bar is how much the
look-ahead inflated that signal's backtest.
""",
    "headline": """
- **IC** = rank correlation between the signal and next month's return, averaged over months.
  0.02 is useful, 0.05 is strong. **t** is Newey-West; |t| > 2 is significant.
- **A** naive: restated numbers, known at quarter end. **B**: restated numbers, known at the
  filing date. **C** true PIT: as-first-reported numbers, known the day after filing.
- **timing** = A − B: bias from using numbers before they were filed.
  **revision** = B − C: bias from using numbers restated later. **total** = A − C.
- **Sharpe** = equal-weight top-minus-bottom decile, annualized.
- Price signals (momentum, reversal, volatility, 52-week high) aren't restated, so their bias
  must be ~0. If it isn't, something is broken.
""",
    "bias_split": """
Each bar is how much mean IC the naive backtest overstates. Purple = timing (A − B), amber =
restatements (B − C). Bars right of zero mean naive looks better than reality. A bar left of
zero means naive *understates* the signal (look-ahead hurt it, e.g. accruals). Short bars on
price signals are expected: they have no look-ahead.
""",
    "ic_by_arm": """
Bars are mean IC per arm. Orange (naive) taller than blue (true PIT) = part of the backtest
was information you couldn't have had. When the three bars are equal the signal is clean.
A negative bar means the signal worked backwards in that period.
""",
    "ic_series": """
Each line is the 12-month rolling average of monthly IC. The gap between orange (naive) and
blue (true PIT) is look-ahead that wouldn't survive live trading. Lines drifting toward zero
= the signal is fading.
""",
    "wealth": """
Long the top decile, short the bottom decile, rebalanced monthly, {weighting}-weighted, before
costs. Log scale: a straight line is a steady return. The gap between the orange and blue
lines is the part of the backtest you couldn't have earned.
""",
    "drawdown": """
Drawdown = how far the strategy is below its previous peak. The true PIT line (blue) is the
pain a live investor would have felt. Naive backtests usually look smoother than reality.
""",
    "lag": """
Each point re-runs the arm with its data made available N trading days later. If the naive
line falls toward the true PIT line as delay grows, the naive edge was early information.
If the true PIT line also falls fast, the signal's value comes from acting quickly after
filings. A flat true PIT line = a slow signal you can trade at leisure.
""",
    "rank_corr": """
Each cell = how alike the two versions rank stocks in that year (Spearman correlation,
averaged over months). 1.0 = same ranking, so look-ahead changes nothing. Lighter cells =
timing or restatements reshuffle which stocks look good. This uses no returns: it shows
*how different* the inputs are, not whether the difference made money. Price signals sit at
1.0 by design.
""",
    "switch": """
Share of stocks that land in a different decile under the two versions. Every switch is a
trade the naive backtest makes that a real investor wouldn't. Spikes usually line up with
earnings seasons, when new quarters arrive in the naive arm weeks before they're filed.
""",
    "slices": """
Each bar stacks the timing (purple) and restatement (amber) bias in mean IC for one
{slice_type}. Tallest bars = where a naive backtest misleads most. Expect timing bias to be
bigger in small caps (slower filers, less coverage) and restatement bias to sit almost
entirely in restaters.
""",
    "signals": """
All signals are ranked across stocks each month-end and z-scored (winsorized at 1%/99%).
"Low is good" signals are flipped so that higher always means a better expected return.
Fundamentals use trailing-twelve-month (TTM) flows and the latest quarter's balance sheet,
as each arm would have seen them on that date. A fundamental older than ~15 months is
treated as missing. Price signals use adjusted closes up to the rebalance day.
""",
}

HOME = """
Quant researchers keep inventing new trading strategies. To judge one, they **backtest** it:
*if this strategy had existed back then, how would it have performed?* The backtest starts the
strategy at a past date and moves the clock forward, much faster than real time. As the clock
moves, new data appears; the strategy reads it and makes decisions, all the way up to today.
Going live is the same process with the clock running at normal speed.

The strategy is allowed to be new; that is the point. But everything it consumes must be
**point-in-time (PIT)**: exactly what was available at that moment on the clock. Using anything
from later is **look-ahead bias**.

Why it matters: systematic strategies operate on thin margins. A real edge is usually small, so
even a little look-ahead can create the whole edge in a backtest, and it disappears the day the
strategy goes live.

A strategy that uses AI has two kinds of input, so the problem involves **two clocks, not one**:
the **data clock** and **the model's own clock**.
"""

HOME_TABLE = """
| | Clock 1: data look-ahead | Clock 2: model look-ahead |
|---|---|---|
| **The input** | The numbers the strategy reads | The AI model the strategy uses |
| **Question** | Was this number available at *t*? | Was this model trained only on what was available at *t*? |
| **Example** | Earnings revised in 2016 used for a 2015 decision | A model trained on text up to 2026 making decisions on 1 January 2019 |
| **Practical symptom** | Trades on numbers nobody had yet | Remembers what happened next (the 2020 crash) |
| **Standard fix** | Point-in-time data: each number only from the day it was published | A point-in-time model: train a separate one for every cutoff date |
| **Open problem** | Well understood; this study measures how much it matters | No known method makes one model behave as of any date |
| **Status here** | Full study on real US stock data | Early research: first experiment done, more running |
"""

CLOCK2 = """
Clock 1 asks whether each **number** was available at time *t*. **Clock 2** asks the same of
the **model**. Large language models (LLMs) are increasingly used to read news and filings for
trading signals, which makes the model one of the strategy's inputs.

### The principle: the model is an input, and inputs must be point-in-time

A backtest asks: *if this strategy had existed back then, how would it have performed with the
inputs available at the time?* The strategy may be new, and today's model designs and training
methods may be new. What must be point-in-time is every input the strategy consumes, and in an
AI strategy that includes the model, through everything it learned.

A model trained on text up to 2026 is not a point-in-time input for a decision on 1 January
2019: it learned from news that had not yet been written. A backtest that uses it no longer
answers the question it asks. The result is not a slightly optimistic answer; like 1 ÷ 0, there
is no valid answer at all.

### The symptom: the model remembers

The obvious, practical consequence is memory. A model that has read about the 2020 crash, a
merger or an earnings miss can recall the outcome, and its "prediction" becomes hindsight.
Memory is real and can be measured, and most work on this problem tries to measure or reduce it.
But it is the symptom, not the cause: a model with no detectable memory would still not be a
point-in-time input.

So the goal is not a model that remembers *less* of the future. It is a model that is a genuine
point-in-time input at every date *t*: trained only on text available at *t*.

### The goal

A single model that, when called with an `as_of` timestamp, **morphs into a model that was
trained only on data up to that moment**, so it is a point-in-time input at any date.

Today, researchers approach this by training a separate model for each cutoff year (see
**Prior work**). That works for early experiments, but a backtest makes decisions every day
across decades, and training thousands of models is impractical.

## How we built point-in-time models for testing

To test anything, we first needed models whose knowledge cutoff we know *exactly*. We trained
them ourselves, on a gaming PC with one NVIDIA RTX 2070 SUPER graphics card (8 GB of memory).

**The base.** Pythia-410M, an open model with 410 million parameters whose training data (the
Pile) was collected in 2020 and is public, so its cutoff can be checked. It knows nothing after
2020.

**One small "delta" per year.** For each year from 2021 to 2024 we trained a LoRA delta: a
small set of extra weights (6.3 million, 1.5% of the model) that adjusts the model without
changing the original. Each delta is trained only on that year's news (WMT News Crawl), on top
of the previous years' deltas, and then frozen. It is 25 MB, against about 800 MB for a full
copy of the model.

**Point-in-time at question time.** `as_of(2022)` loads the base model plus the 2021 and 2022
deltas, and nothing later. When the 2022 delta was trained, no later delta existed yet, so
`as_of(t)` has never been updated on text written after *t*.
"""

CLOCK2_MODELS = """
| Models we trained | Trained on | Used for |
|---|---|---|
| Yearly deltas 2021 to 2024, three independent runs | each year's news only, 4M tokens a year | Experiment 1: point-in-time models `as_of(2020)` to `as_of(2024)` |
| Yearly deltas 2021 to 2024, with 4 times the text | 16M tokens a year | Does more text per year change the picture? |
| A deliberately "leaky" model | 2021 to 2024 news mixed together | Experiment 2: a model that knows the future, on purpose |
| A "future direction" model and two unlearning runs | 2023 to 2024 news | Experiment 2: attempts to make the leaky model forget |

In total: 16 yearly deltas and 4 more models for Experiment 2, about 13 hours of GPU time on
one gaming PC, including the tests.
"""

CLOCK2_ILLUSTRATION = (
    "This setup is a <b>controlled test bed, for testing and illustration</b>: a small model, "
    "yearly steps, and models trained in order from scratch. It gives us point-in-time models we "
    "can trust, so we can check whether the tests catch leaks. It is not the goal. "
    "<b>Inventing a real time-travel capability, one model that can be set to any date, is the "
    "open research problem this project is about.</b>"
)

CLOCK2_TEST = """
**The test.** 43 dated fact probes, each a sentence the model must complete, such as
*"In late 2021, the World Health Organization named a new coronavirus variant ..."*.
The score is how much more likely the model finds the true answer (*Omicron*) than the best
wrong one (a log-probability gap: +1 means about 2.7 times more likely). Passing basic tests
proves little; the benchmarks that matter are the ones that actively create opportunities for
implicit cheating. So the probes come in four kinds:

- **New**: facts that could not be guessed before their year (Omicron, ChatGPT, FTX).
- **Tempting**: facts guessable from older knowledge (Russia invading *Ukraine*, after 2014).
  A model can score well on these without any leak, so they test the test.
- **Flip**: facts whose answer changed (who is President, who is the UK monarch).
- **Controls**: facts known before 2021 (Paris chosen for 2024 in 2017), which should not
  depend on the cutoff at all.
"""

CLOCK2_RESULTS = """
### What it shows

- **Knowledge arrives on schedule.** New facts stay flat in every model before their year,
  then jump. In each of three independent training runs, 32 to 34 of the 36 dated facts rise
  when the clock reaches their year, and the jump is about ten times larger than the
  difference between runs.
- **Late events arrive a year late.** ChatGPT launched on 30 November 2022 and only shows up in
  the 2023 model; Olaf Scholz (December 2021) and FTX (November 2022) arrive partly a year late.
  The news is grouped by the year it was collected, so December stories often land in the next
  year. Late is the safe direction; early would be a leak.
- **No future knowledge in earlier models.** On held-out news, no `as_of(t)` model does as well
  on a later year's news as the model that has actually read that year.
- **Rising scores before a fact's year are not proof of a leak.** Guessable facts drift upward
  early: "Trump defeated Kamala Harris" already gains +2.6 by 2021, three years before the
  election, because Harris was in the news as vice president. This model *cannot* have leaked,
  so the drift must come from prior knowledge. Any test for leakage needs tempting probes and
  controls to tell the two apart.

### Limits, stated plainly

- Facts whose answer *changed* move the right way but never fully flip: the 2024 model still
  prefers "Queen Elizabeth" to "King Charles". 4M tokens a year is not enough to overturn a
  strong old belief.
- Some facts are never learned (the *Ever Given* blocking the Suez Canal).
- Controls move a little when their topic is in the news (Paris: +1.1 by 2024).
- Numbers are averages of three training runs with different random seeds; error bars show
  the spread between runs. It is still a small model, so differences below about 1 point
  should not be read as real.

### More text per year: 4 times the news

The same experiment with 16 million tokens of news a year instead of 4 million (one run):

| | 4M tokens a year | 16M tokens a year |
|---|---:|---:|
| Average jump of new facts at their year | +1.5 | **+3.4** |
| Average change the year *before* (a leak would show here) | 0.0 | 0.0 |
| Dated facts rising at their year | 32 to 34 of 36 | 33 of 36 |
| "King Charles" vs "Queen Elizabeth" in the 2024 model | −1.8 | −0.4 |

More text makes each year's knowledge arrive more than twice as strongly, while the years
before it stay flat: the clock stays clean. The answer that changed in 2022 gets much closer
to flipping, but still does not, so overturning an old belief needs more than this.
"""

CLOCK2_UNLEARN = """
## Experiment 2: can a model unlearn the future?

Real LLMs are trained on everything at once. So the harder half of the problem is the reverse:
take a model that already knows the future and make it behave like a point-in-time model.
This is **selective unlearning**.

**Setup.** A deliberately leaky model: the same base model, trained on 2021 to 2024 news mixed
together. The target is the forward-built `as_of(2022)` from Experiment 1, which is
point-in-time by construction. Two common unlearning methods try to close the gap:

- **Task-vector negation:** learn the direction in which 2023 to 2024 news moves the model,
  then subtract it, at strength 0.5, 1 and 1.5.
- **Gradient ascent:** train the model to get *worse* at 2023 to 2024 news while staying good
  at 2021 to 2022 news, for 100 and 300 steps.

They are judged on the 13 probes where the leaky model clearly knows more than the
point-in-time model, and on how much worse each model becomes at reading held-out news.
"""

CLOCK2_UNLEARN_RESULTS = """
**What it shows**

- **Removing the future breaks the model.** Subtracting half of the "future direction"
  removes 44% of a typical leak and makes the model 15% worse at reading news. Subtracting
  enough to remove the leaks completely makes it nearly three times worse.
- **The tests caught a method that only looked like it worked.** On a simple average over
  future facts, gradient ascent appears to remove the most. In fact it damaged the model
  across the board (77% to 96% worse at reading news), wrecked controls, and the clearest leak,
  "Biden endorsed Kamala Harris", got *stronger* (score 4.5 to 9.7). This is why the benchmark
  creates opportunities for implicit cheating and includes controls.
- **No setting comes close to the point-in-time model.** The forward-built `as_of(2022)` has
  the target behaviour at no cost, because it never saw the future. Unlearning can at best
  make a model *look* point-in-time on tests; it cannot guarantee it.

**Limits.** One training run, a small model, and simple versions of each method; stronger
unlearning methods exist and are the next step. The leaky model also saw twice as much text
in total, so part of its extra knowledge of 2021 to 2022 facts is simply more practice.
"""

CLOCK2_TAKES = {
    "event": (
        "Every fact lined up on the year it became knowable. **New** facts (blue) stay flat "
        "until that year, then jump. **Tempting** facts (amber) creep up early from older "
        "knowledge, which is why they are kept separate."
    ),
    "event_more": (
        "<p>x = model cutoff minus the fact's year: 0 is the first model that has read news from "
        "the year of the fact. Thin lines are single new facts; thick lines are averages. "
        "Each point averages the facts that have a model at that offset, so the far left and "
        "right average fewer facts (the 2021 facts have no models 2 or 3 years before them). "
        "The axis stops at +6 so the averages are readable; Omicron (+13) and ChatGPT (+9) "
        "rise above it.</p>"
    ),
    "probe": (
        "Pick any fact. The shaded area is before the fact's year: a leak would show up as a "
        "rise inside it."
    ),
    "unlearn": (
        "Each point is one attempt to make the leaky model point-in-time. Up is better (more of "
        "each leak removed); left is better (less damage). The star is the forward-built "
        "as_of(2022): every leak absent, no damage."
    ),
    "heat": (
        "All 43 probes. Blue = the model moved toward the true answer compared with the 2020 base; "
        "the dot marks the year each fact became knowable."
    ),
}

CLOCK2_PRIOR = """
### One model per cutoff: today's approach

The careful way to get a model that knows nothing after date *t* is to train it only on text
written before *t*. Several research groups have done this, building a separate model for
each cutoff year:

| Work | Models | Cutoffs |
|---|---|---|
| **ChronoGPT**, He, Lv, Manela & Wu (2025), *Chronologically Consistent Large Language Models* | 26 models of 1.5B parameters | Every year-end, 1999 to 2024 |
| **DatedGPT**, Yan et al. (2026) | 12 models of 1.3B parameters | Every year, 2013 to 2024 |
| **Time Machine GPT (TiMaGPT)**, Drinkall et al. (2024) | GPT-2-small sized models | Yearly |

ChronoGPT in particular is valuable work. It sets out to give researchers language models that
are **chronologically consistent**: each model has only ever read text from before its cutoff
date, so it can be used to study financial news without look-ahead. It shows that such a model
can still be useful for reading financial news, and its yearly models are freely available.
This project uses them as the **ground truth** that future experiments are judged against.

Its limitation is the one this research is about: the clock only moves in **one-year steps**,
and each step is a whole separately trained model. That makes it an excellent yardstick and a
good illustration of the problem, but not a solution to it.

### Why one model per cutoff limits time travel

These limits come from the method itself, not from how carefully it was done. Training only on
text written before *t* is the only way known to *guarantee* a cutoff, and so far that has
meant a new full model for every date.

- **Cost grows with every cutoff.** Each extra date means another full model. Yearly is the
  finest published; a backtest that trades daily for 25 years would need thousands of models.
- **A coarse clock is stale or leaky.** With year-end models, a decision in July 2015 must use
  the 2014 model (six months out of date) or the 2015 model (six months of the future).
- **It only works for models you train yourself.** It cannot be applied to an existing model
  whose training data cannot be audited, which includes almost every strong modern LLM.

### What this research tries instead

As far as I can find, there is no published method that takes **one** model and sets its
knowledge to an arbitrary date, or that makes a model which already knows the future reliably
forget it. That open problem is what Clock 2 targets:

1. **Forward (Experiment 1, done):** one base model plus small yearly deltas, switched with
   `as_of(t)`. It keeps the guarantee of retraining (no training on text after *t*) at 25 MB per
   year instead of a new model. The building blocks (LoRA adapters) already exist; what is new
   is using them as a clock, and a test that tries to catch leaks.
2. **Reverse (Experiment 2, first attempt):** start from a model that already knows the future
   and remove that knowledge. First result: simple unlearning methods cannot do it without
   damaging the model (see **Results**). Next: stronger methods, and judging against
   ChronoGPT's vintages too.
3. **Finer clocks:** monthly or daily deltas, and what they cost to store and switch.
4. **Backtest tie-in:** score dated news with `as_of(t)` and with a leaky model, and measure the
   look-ahead bias in returns, as Clock 1 does for data.
"""

SIGNALS_SHORT = (
    "**10 fundamental signals** test for look-ahead. **5 price signals** are the control "
    "group: prices aren't restated, so their A, B and C results must match."
)


# ------------------------------------------------------------------------------------------
# the experiment write-up
# ------------------------------------------------------------------------------------------
def _verdict(frac: float) -> str:
    if frac >= 0.75:
        return "✅ Supported"
    if frac >= 0.5:
        return "🟡 Partly supported"
    return "❌ Not supported"


def hypotheses(T: dict[str, pl.DataFrame]) -> list[dict[str, str]]:
    """Each hypothesis with its prediction, what the run found, and a verdict.

    Verdicts are computed from the run, not written by hand, so they stay honest if the
    data or settings change.
    """
    head = headline_from_tables(T)
    eff = T["effects"]
    fund = head.filter(~pl.col("signal").map_elements(is_price, return_dtype=pl.Boolean))
    price = head.filter(pl.col("signal").map_elements(is_price, return_dtype=pl.Boolean))
    out: list[dict[str, str]] = []

    # H1 naive overstates fundamentals
    sig_up = fund.filter((pl.col("total") > 0) & (pl.col("t_total") > 2))
    sig_down = fund.filter((pl.col("total") < 0) & (pl.col("t_total") < -2))
    top = fund.drop_nulls("total").row(0, named=True) if fund.height else None
    found = f"**{sig_up.height} of {fund.height}** fundamental signals look significantly better in the naive backtest."
    if top:
        found += (
            f" Worst case: **{top['signal']}**, IC {top['mean_ic_A']:.3f} naive vs "
            f"{top['mean_ic_C']:.3f} true PIT"
        )
        if _ok(top.get("sharpe_A")) and _ok(top.get("sharpe_C")):
            found += f" (Sharpe {top['sharpe_A']:.2f} vs {top['sharpe_C']:.2f})"
        found += "."
    if sig_down.height:
        verb = "looks" if sig_down.height == 1 else "look"
        found += (
            f" Exception: {', '.join(sig_down['signal'].to_list())} {verb} slightly *worse* "
            "in the naive backtest."
        )
    out.append(
        {
            "id": "H1",
            "claim": "A naive backtest makes fundamental signals look better than they really are.",
            "predict": "Arm A (naive) shows a higher IC than arm C (true PIT) for most fundamental signals.",
            "found": found,
            "verdict": _verdict(sig_up.height / fund.height if fund.height else 0),
        }
    )

    # H2 timing beats restatement
    tim, rev = bias_split(fund) if fund.height else (0.0, 0.0)
    share = tim / (tim + rev) if tim + rev > 0 else 0.0
    out.append(
        {
            "id": "H2",
            "claim": "Most of the bias comes from timing, not from restated numbers.",
            "predict": "The timing part (A − B) is much bigger than the restatement part (B − C).",
            "found": f"Timing is **{share:.0%}** of the total bias; restatements are {1 - share:.0%}.",
            "verdict": _verdict(share),
        }
    )

    # H3 news-like signals are most exposed
    grp = fund.with_columns(
        pl.col("signal").map_elements(exposure, return_dtype=pl.String).alias("exp")
    )
    hi = grp.filter(pl.col("exp") == "high")["total"].drop_nulls()
    lo = grp.filter(pl.col("exp") == "low")["total"].drop_nulls()
    if hi.len() and lo.len():
        m_hi, m_lo = float(hi.mean()), float(lo.mean())  # type: ignore[arg-type]
        ratio = m_hi / m_lo if m_lo > 0 else math.inf
        frac = 1.0 if m_hi > 2 * max(m_lo, 0) and m_hi > 0 else (0.5 if m_hi > m_lo else 0.0)
        found = (
            f"Average bias **{m_hi:.3f} IC** for earnings-driven signals vs **{m_lo:.3f}** for "
            "slow balance-sheet signals"
            + (f" ({ratio:.0f}× larger)." if math.isfinite(ratio) and ratio > 1 else ".")
        )
        out.append(
            {
                "id": "H3",
                "claim": "The more a signal depends on the latest earnings, the bigger the bias.",
                "predict": "Earnings yield, ROE, cash-flow yield, sales growth and earnings surprise "
                "are hit harder than book-to-price, asset growth, net issuance and accruals.",
                "found": found,
                "verdict": _verdict(frac),
            }
        )

    # H4 price controls show nothing
    if price.height:
        worst = float(price["total"].abs().max() or 0.0)  # type: ignore[arg-type]
        out.append(
            {
                "id": "H4",
                "claim": "Signals built only from prices show no bias (the control group).",
                "predict": "Prices are never restated and don't wait for a filing, so A, B and C give "
                "identical results for momentum, reversal, volatility and 52-week high.",
                "found": f"Largest bias across the {price.height} price signals: **{worst:.4f} IC** "
                "(identical in every arm). The method doesn't invent bias where none can exist.",
                "verdict": _verdict(1.0 if worst < 1e-6 else 0.0),
            }
        )

    # H5 small caps
    size = eff.filter((pl.col("slice_type") == "size") & (pl.col("effect") == "total"))
    hi_sigs = [s for s in fund["signal"].to_list() if exposure(s) == "high"]
    wins, n = 0, 0
    for s in hi_sigs:
        by_size = {
            r["slice"]: r["mean_diff"]
            for r in size.filter(pl.col("signal") == s).iter_rows(named=True)
        }
        if _ok(by_size.get("small")) and _ok(by_size.get("large")):
            n += 1
            wins += by_size["small"] > by_size["large"]
    if n:
        out.append(
            {
                "id": "H5",
                "claim": "The bias is bigger for small companies.",
                "predict": "Small caps file later and get less attention, so early knowledge of their "
                "results is worth more.",
                "found": f"Bias is larger in small caps than large caps for **{wins} of {n}** "
                "earnings-driven signals.",
                "verdict": _verdict(wins / n),
            }
        )

    # H6 delay closes the gap
    if "lag_sweep" in T and T["lag_sweep"].height:
        ls = T["lag_sweep"]
        closed = []
        max_lag = int(ls["extra_lag"].max())  # type: ignore[arg-type]
        min_lag = int(ls["extra_lag"].min())  # type: ignore[arg-type]
        for s in hi_sigs:
            g = ls.filter(pl.col("signal") == s)

            def v(arm: str, lag: int, g: pl.DataFrame = g) -> float | None:
                r = g.filter((pl.col("base_arm") == arm) & (pl.col("extra_lag") == lag))
                return r["mean_ic"][0] if r.height else None

            a0, a1, c0 = v("A", min_lag), v("A", max_lag), v("C", min_lag)
            if _ok(a0) and _ok(a1) and _ok(c0) and a0 - c0 > 1e-4:  # type: ignore[operator]
                closed.append(min(1.0, (a0 - a1) / (a0 - c0)))  # type: ignore[operator]
        if closed:
            avg = float(np.mean(closed))
            out.append(
                {
                    "id": "H6",
                    "claim": "Delaying the naive data removes the fake edge.",
                    "predict": "If the extra IC really comes from knowing results early, pushing arm A's "
                    "data back in time should shrink it toward arm C.",
                    "found": f"A {max_lag}-trading-day delay closes **{avg:.0%}** of the A-to-C gap on "
                    "average across the earnings-driven signals.",
                    "verdict": _verdict(avg),
                }
            )
    return out


def _meaning(hyp: list[dict[str, str]]) -> str:
    ok = {h["id"]: h["verdict"].startswith("✅") for h in hyp}
    parts = []
    if ok.get("H1"):
        parts.append("A naive backtest can make a mediocre signal look like a great one.")
    else:
        parts.append("Look-ahead changes some backtests, but not most of them.")
    if ok.get("H2"):
        parts.append(
            "The fake part comes almost entirely from **using results before they're "
            "published**, not from later corrections."
        )
    if ok.get("H3"):
        parts.append("The more a signal leans on fresh earnings news, the bigger the illusion.")
    if ok.get("H1") or ok.get("H2"):
        parts.append("The fix is simple: only use a number from the day it was filed.")
    if ok.get("H4"):
        parts.append(
            "\n\nPrice-based signals, which can't peek ahead, were unaffected. That shows the "
            "method measures real look-ahead and doesn't invent it."
        )
    return " ".join(parts)


def experiment_md(T: dict[str, pl.DataFrame], meta: dict[str, Any]) -> str:
    """Full experiment write-up in Markdown, with verdicts computed from the run."""
    hyp = hypotheses(T)
    n_sup = sum(h["verdict"].startswith("✅") for h in hyp)
    span = f"{meta.get('first_rebalance', '?')[:7]} to {meta.get('last_rebalance', '?')[:7]}"
    n_months = meta.get("n_rebalances", "?")
    med = meta.get("median_universe")
    univ = f"about {med:,.0f}" if isinstance(med, int | float) else "thousands of"
    meaning = _meaning(hyp)
    rows = "\n".join(
        f"""
### {h["id"]}. {h["claim"]}
- **Prediction:** {h["predict"]}
- **Result:** {h["found"]}
- **Verdict:** {h["verdict"]}
"""
        for h in hyp
    )
    return f"""
## The problem: backtests that know the future

A **backtest** tests an investing rule on history: "if I had bought cheap stocks every month
since 1998, how would I have done?" It's how almost every quant strategy gets judged.

The catch is the data. A database you download today shows each company's numbers as they
look *today*. Two things are wrong with that:

1. **Numbers arrive late.** A quarter ends on 31 March, but the company files its report
   weeks later, often in May. A backtest that uses the March numbers on 31 March is
   trading on information nobody had yet.
2. **Numbers get changed.** Companies restate past results. Today's database often shows the
   corrected figure, not the one investors actually saw.

Both leak the future into the past. This is **look-ahead bias**. The fix is to be
**point-in-time (PIT)**: at each date, use only what was public on that date. This is the
**data clock**: every number a backtest uses must have been available at the moment of each
decision. (Clock 2 applies the same rule to the AI model itself: the model's own clock.)

It's like grading a weather forecaster using tomorrow's newspaper. The forecaster looks
brilliant, but only because of information they never had. In the same way, a backtest that
"knows" in 2007 which banks will collapse in 2008 looks exceptional, then fails completely
in live trading.

## The question

**How much of a stock signal's backtested performance is really look-ahead, and where does
it come from: late filings or restated numbers?**

## The experiment

Run the same strategy three times. Same stocks, same rules, same months. The only thing
that changes is *what the strategy is allowed to know, and when*:

| Arm | Which numbers | Usable from | What it represents |
|---|---|---|---|
| **A naive** | Latest (restated) | Quarter end | A careless backtest |
| **B timing-fixed** | Latest (restated) | Filing date | Fixes timing only |
| **C true PIT** | As first reported | Day after filing | What was really knowable |

The gaps split the bias into two parts:
- **A − B = timing bias** (using numbers before they were filed)
- **B − C = restatement bias** (using numbers corrected later)

**Data.** US stocks from {span} ({n_months} month-ends, {univ} stocks a month), including
companies that later went bust or were delisted, so the test isn't limited to survivors.

**Signals.** 15 well-known signals: 10 built from company accounts (value, quality, growth,
earnings news) and 5 built only from prices (momentum, mean reversion, volatility). See the
Signals page.

**Measures.** *IC*, the rank correlation between a signal and next month's return (0.02 is
useful, 0.05 is strong), and the *Sharpe ratio* of a portfolio that buys the top 10% and
shorts the bottom 10%.

**Checks built in:**
- **Control group.** Price signals can't have look-ahead, so they must show zero bias.
- **Tested on fake data first.** Before touching real data, the method was run on synthetic
  stocks with look-ahead planted on purpose. It had to find the planted bias, and find none
  where there wasn't any. (See `tests/test_end_to_end_synthetic.py`.)
- **Delay test.** Push the naive data back 1 to 60 trading days and watch whether the fake
  edge fades.

## Hypotheses and results

**{n_sup} of {len(hyp)} hypotheses are supported** by the data.
{rows}

## What it means

{meaning}

Does the honest backtest also predict real performance better? The **Out-of-sample** page
checks exactly that: it compares each backtest with what the signals actually earned after a
cutoff date.

## Limits

- **Statistics, not proof.** The results support the hypotheses; they don't prove them.
  Small effects can still be noise.
- **No trading costs.** Real returns would be lower for every arm.
- **US stocks, monthly rebalancing, one data source.** Other markets or faster strategies
  could differ.
- **Clock 1 only.** The second clock, an AI model trained on text written after the
  decision date, is studied separately in Clock 2.
"""
