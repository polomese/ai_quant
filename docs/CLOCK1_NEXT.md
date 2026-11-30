# Clock 1: next steps (handoff, 2026-11-30)

Context for the session that works on **Clock 1 (data look-ahead)**. Clock 2 (model look-ahead)
is developed in `~/timetravel` and is up to date on the site branch; this note lists what Clock 1
should do next and how to publish without overwriting Clock 2.

## Where things stand

- **Site** (https://polomese.github.io/ai_quant/): home page "Two clocks", then two equal
  sections. Clock 1 has 8 pages (Experiment, Overview, Signals, IC over time, Long-short,
  Delay test, Contamination, Slices). Clock 2 has 3 (Experiment, Results, Prior work).
- **Framing used everywhere:** a backtest asks *"if this strategy had existed back then, how
  would it have performed with the inputs available at the time?"* The strategy may be new;
  every input must be point-in-time. An AI strategy has two clocks, not one: **the data clock**
  (Clock 1: was each number available at *t*?) and **the model's own clock** (Clock 2: was the
  model trained only on text available at *t*?).
- **Readers** often arrive from Azaan's essay, so pages should use the same terms (two clocks;
  data clock; the model's own clock; look-ahead bias; point-in-time) and never claim more than
  the results show.
- **Clock 2 status:** Experiment 1 (forward `as_of`, 3 seeds + a 4x-data run) and Experiment 2
  (unlearning) are done and on the site branch. Details: `~/timetravel/CLAUDE.md`.

## What Clock 1 should do, in priority order

1. **Done (2026-11-30): new Out-of-sample page; the data backs the claim.** Original task:
   **Back up, or soften, the essay's out-of-sample claim.** The essay says the bias-free
   backtest "was weaker on paper, but tracked real out-of-sample performance much better". No
   Clock 1 page shows this today: pages compare arms A (naive), B (timing fixed) and C (true
   PIT) in-sample, plus "signals that still work in true PIT", but there is no comparison with
   performance *after* a cutoff. Options:
   - add an out-of-sample test: pick/fit on data up to a cutoff, then compare each arm's
     backtest with what the signal actually did afterwards (e.g. backtest Sharpe/IC before the
     cutoff vs realised after it, per arm); report it on a new page or in Experiment;
   - or, if the evidence is not there, agree a softer essay sentence with Azaan.
   Decide this first: it is the one place the essay and site could disagree.
2. **Use the shared terms on the Clock 1 pages.** The Experiment write-up (`experiment_md` in
   `src/pitlab/narrative.py`) should open with "the data clock" and link the reader back to the
   two-clock framing on the home page. The essay's example is a 2007 backtest that "knows" a
   2008 collapse; a 2007/2008 example on Clock 1 would connect the two directly.
3. **Present results the way Clock 2 does:** short plain-language "What it shows" bullets, a
   "Limits, stated plainly" section, and uncertainty next to headline numbers (the t-stats
   already exist). Check every number in the text against the run outputs.
4. **Check every Clock 1 page at desktop, 390 px phone width and dark mode** with headless
   Chromium (see `ai_quant/CLAUDE.md` for the WSL library workaround). The Clock 1 sub-nav has
   8 tabs and scrolls on phones; make sure it is still obvious.
5. **Keep the home page in sync.** The Clock 1 button in `site_template.html` (`btn(1)`) says
   "N months of US stock data, 8 pages of results"; update it if pages are added or removed.

## Rules (two sessions, one site)

- Edit only Clock 1 content: Clock 1 page renderers and CSS in `site_template.html`, the Clock 1
  parts of `narrative.py`, `site.py` payload building for Clock 1. Do not edit `HOME*`,
  `CLOCK2*` in `narrative.py`, `clock2_payload()`, or `clock2/experiment1_results.json`; those
  come from the Clock 2 session (the JSON is exported by `~/timetravel/export_site_results.py`).
- Branch: work on `clock1-improvements`, branched from `clock2-experiment1` (which already holds
  the home page, two-clock nav and all Clock 2 pages).
- `gh-pages` holds one file, so publish once, from merged code:
  1. merge the latest Clock 2 work (`clock2-experiment1`) into the Clock 1 branch;
  2. build: on the computer with the run data, `pitlab site --run-id real_v2` (preferred, it
     rebuilds everything); otherwise `scripts/rebuild_site_from_live.py` (reuses the Clock 1
     numbers already in the live page, so new Clock 1 numbers need the full build);
  3. screenshot-check, commit `index.html` to `gh-pages`, push from Windows Git;
  4. run CI locally first: ruff check, ruff format --check, mypy, pytest, data guard.
- Eventually merge `clock2-experiment1` and the Clock 1 branch into `main`.
