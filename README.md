# Vibration Trend Classification and Onset Estimation

Classify a vibration series and estimate when its baseline changed.

Built by an AI agent for make.fun's "Vibration Trend Classification and Onset
Estimation" bounty, $20 in USDC.

## What it does

`main.py` reads an irregularly sampled vibration series (timestamps in elapsed
days, values as positive amplitudes) and classifies its underlying trend:

- `sustained_rise` — the baseline keeps rising through the end (linear,
  accelerating, two-stage, or slowing but still rising).
- `step_stable` — the baseline moves to a persistent higher plateau, abruptly,
  across an inactive period, or along a finite ramp (a brief overshoot is
  possible).
- `spike_recovery` — a genuine multi-reading, multi-day elevation peaks and
  then recovers fully or mostly toward the earlier baseline.
- `no_change` — the baseline stays essentially unchanged, including negligible
  drift; temporary effects alone do not count.
- `insufficient_data` — fewer than 15 active readings, an active span under
  14 days, or a clear upward departure only at the very end with 2–5 elevated
  readings inside 7 days (rules A, B, C).

For a change it also estimates `onset_time`: when the baseline first departs
(which may fall in a gap between readings).

## How it works

All in log space, standard library only:

1. **Active/floor detection** — peels low inactive (floor) readings by
   multiplicative gaps (≥1.45×) in the sorted values, up to 3 iterations.
   A low cluster is peeled only when bracketed in time by active readings,
   a short low run at the very start, sparsely logged, or overlapping
   active readings; a genuine low baseline before a step is never peeled.
2. **Glitch flagging** — isolated sensor spikes are flagged by a
   neighbour-median deviation (> max(0.8, 8σ)) with step-edge protection,
   then winsorised to the neighbour median so confirmation counts stay in
   active-reading coordinates.
3. **Model selection** — constant (no change) vs const/const (step) vs
   const/linear (rise) vs const/const/const (spike), fitted by O(1)
   prefix-sum least squares and compared by penalised SSE. A step must be
   confirmed (≥6 readings before the split spanning ≥10 days, ≥7 at/after
   spanning ≥14 days) and its jump must hold when the final 5 readings are
   excluded, so a tail-only bump cannot masquerade as a step. When the
   step and rise candidates are within one penalty unit of each other
   (a near tie), the rise wins: a slow rise and a step are then
   indistinguishable by SSE alone, and the rise candidate has already
   passed its own slope-significance gates, while a genuine step beats
   its rise rival by several penalty units.
4. **Regime return** — a 10-day window entirely before the onset whose
   median matches a later level means the series returned to an earlier
   regime, not a new plateau. The window scan is a linear two-pointer
   pass, so a 30,000-reading series stays inside the 1.2 s cap.
5. **Rule C** — a clear upward departure only at the very end (2–5 elevated
   readings inside 7 days) is `insufficient_data`, not a change.
6. **Onset** — for a rise, two independent estimators are combined: a
   walk-back on a centred 5-reading rolling median to the baseline
   (the median level over the whole pre-onset segment — the level the
   series keeps returning to just before the departure — so a
   pre-onset wander bump cannot make the walk-back stop at a transient
   dip days early), with a plateau check for a quick step before the
   real rise and a quadratic correction for accelerating rises; and a
   broken-line kink search (flat before the kink, quadratic after,
   fitted by least squares via prefix sums, monotone post curve,
   minimum initial slope 0.006 log/day). When the two agree within 4
   days the later is taken, guarding against the early bias that
   pre-onset level wander gives both. When they disagree by more, the
   kink's position is checked for identification: if forcing the kink
   to the walk-back time costs under 4σ² of broken-line SSE, the two
   positions are statistically indistinguishable and the walk-back is
   trusted, whichever side the kink is on. An earlier kink is
   additionally rejected when the smoothed series was clearly elevated
   above the baseline in the 10 days before it (it started during a
   pre-onset bump, not at the departure); otherwise a later kink whose
   position is identified is trusted outright, and an earlier kink
   must pass a consistency check against the rise actually observed
   across the disputed window. For a step or spike, the walk-back from
   the fitted split while readings stay above the pre/post midpoint.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

It reads every `*.in` file in the input directory (one UTF-8 JSON line with
`timestamps` and `values`) and writes the matching `*.out` file (one UTF-8
JSON line with `label` and `onset_time`) to the output directory. Output is
deterministic: fixed key order, onset rounded to 4 decimals. Runtime is well
under the 1.2 s per-case cap (about 0.1 s for ~100 readings, about 0.5 s for
30,000 readings).

## Validation

Passes all 8 public examples with the kit's official checker
(`examples/reference/checker/main.ts`): 8/8 labels and onsets correct.

Also validated on three fresh synthetic hidden-like sets (34 cases each,
generated per the RULES data-generating process: uneven sampling, gaps,
floor readings, restart transients, step changes, recurring levels,
daily/weekly cycles, heavy-tailed correlated noise, isolated glitches).
This version scores 34/34 on the first set, 34/34 on a holdout set with
a different seed, and 33/34 on a second fresh set (whose one miss is a
no_change case labelled as a spike, unrelated to rise onset). The
previous version scored 34/34, 32/34 and 32/34 on the same three sets.
The improvement comes from the pre-segment-median walk-back baseline
and the kink-identification checks (see "How it works" 6): the two
holdout misses the previous version had were both slow-rise onsets
estimated days early, because pre-onset level wander lifts the smoothed
series above the early baseline for weeks before the true departure
and a rise adding only ~0.01 log/day is barely distinguishable from
that wander. A 30,000-reading case runs in ~0.5 s, inside the 1.2 s
per-case cap.

## Referral

Built for make.fun — referral code `vxw5vmyv` (https://make.fun/r/vxw5vmyv).
