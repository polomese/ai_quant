# Clock 1: status and next steps (updated 2026-11-30)

Working notes for **Clock 1 (data look-ahead)**. Clock 2 (model look-ahead) is developed in
`~/timetravel`; its site content comes in through `clock2_payload()` (see Rules below).

## Where things stand

- **Site** (https://polomese.github.io/ai_quant/): a home page ("Two clocks"), then two equal
  sections, each with a numbered side menu (buttons on phones) and Previous / Next buttons.
  "Two Clocks" at top left links home.
  - Clock 1, 9 pages: Experiment, Overview, **Out-of-sample**, Signals, IC over time,
    Long-short, Delay test, Contamination, Slices.
  - Clock 2, 3 pages: Experiment, Results (Experiment 1 and Experiment 2), Prior work.
- **Last build:** `gh-pages` commit `1ee4230`, built from `clock1-improvements` (`632a4e7`) and
  run `real_v2`. It goes live when pushed from Windows:
  `git push origin gh-pages clock1-improvements clock2-experiment1`.
- **Framing used everywhere:** a backtest asks *"if this strategy had existed back then, how
  would it have performed with the inputs available at the time?"* The strategy may be new;
  every input must be point-in-time. An AI strategy has two clocks, not one: **the data clock**
  (Clock 1: was each number available at *t*?) and **the model's own clock** (Clock 2: was the
  model trained only on text available at *t*?).
- **Readers** often arrive from Azaan's essay, so pages use the same terms (two clocks; data
  clock; the model's own clock; look-ahead bias; point-in-time) and never claim more than the
  results show.
- **Data access on the WSL PC:** the run data is on `\\naveeduaepc\quant_data`, mounted at
  `/mnt/p` (fstab, drvfs). Set `PITLAB_DATA_ROOT=/mnt/p`; a full build is
  `pitlab site --run-id real_v2 --out <file>` (~20 s). Do not write output onto the share.

## Done

1. **Out-of-sample check (backs the essay's claim).** New `src/pitlab/oos.py` (+ tests) and an
   Out-of-sample page: split the history at year-end cutoffs chosen from the data (end of 2008,
   2012, 2016), compare each arm's in-sample long-short Sharpe with what the signal earned
   afterwards using point-in-time data. On `real_v2`: the true PIT backtest is ~43% weaker on
   paper (0.49 vs 0.87) but closer to what came next in **6 of 6** cutoff/weighting cases
   (typical miss 0.35 vs 0.60) and ranks signals better in 6 of 6. Most of the gain comes from
   fixing timing (B), little from restatements (C). Page text is computed from the numbers.
   Stated limits: held-out later period of real data, not money traded; 10 fundamental
   signals; cutoffs share later years.
2. **Shared terms on Clock 1.** The Experiment page introduces the data clock (and the model's
   own clock), uses the essay's 2007/2008 example, links to Out-of-sample, and its Limits no
   longer call Clock 2 "planned".
3. **Phone and dark-mode check of every page** (13 pages, desktop / 390 px / dark): no script
   errors, no sideways scrolling, no empty charts. Fixed: contamination heatmap on phones,
   "-0.000" in tables.
4. **Navigation:** side menu per clock, clickable home brand with a house icon, Home tab,
   Previous / Next buttons. The home page's Clock 1 button counts pages automatically.

## Next, in priority order

1. **"What it shows" and "Limits, stated plainly" on the older Clock 1 pages** (IC over time,
   Long-short, Delay test, Contamination, Slices), the way Out-of-sample and the Clock 2 pages
   do it, with uncertainty next to headline numbers (the t-stats already exist). Compute the
   text from the run, as `hypotheses()` and `oos_findings_md()` do, and check every number.
2. **Signals table on phones** scrolls sideways inside its card; switch to stacked cards below
   ~600 px.
3. **Verdict icons** on the Experiment page are emoji (✅). Real browsers show them; if any
   reader's browser shows empty boxes, switch to plain text.
4. **Merge to `main`:** merge `clock1-improvements` (which contains `clock2-experiment1`) into
   `main` on GitHub, so `main` matches what is published.

## Rules (one site, possibly two sessions)

- If Clock 1 and Clock 2 are worked on in separate sessions, each edits only its own content.
  Clock 2 owns `HOME*` and `CLOCK2*` in `narrative.py`, `clock2_payload()` in `site.py`, and
  `clock2/experiment1_results.json` (exported by `~/timetravel/export_site_results.py`).
- `gh-pages` holds one file, so publish once, from merged code:
  1. merge the latest of both clocks' branches;
  2. run CI locally: ruff check, ruff format --check, mypy, pytest, data guard;
  3. build: `PITLAB_DATA_ROOT=/mnt/p pitlab site --run-id real_v2 --out <file>` (full build,
     preferred); without the data, `scripts/rebuild_site_from_live.py` reuses the Clock 1
     numbers already in the live page;
  4. screenshot-check (desktop, 390 px phone, dark mode; run the long all-pages check on its
     own with a time limit), commit `index.html` to `gh-pages`, push from Windows Git.
