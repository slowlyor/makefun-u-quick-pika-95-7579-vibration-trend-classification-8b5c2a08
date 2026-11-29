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
   multiplicative gaps in the sorted values, so inactive periods logging a
   low floor do not masquerade as a baseline.
2. **Glitch flagging** — isolated sensor spikes are removed (a reading far
   from the median of its neighbours), while step edges are protected.
3. **Baseline** — a trimmed median of the early readings, cross-checked
   against the lowest early bin medians.
4. **Change detection** — a changepoint scan (post-6 vs pre-20 medians, with
   a sustained-elevation check) or a gradual-trend test on binned medians.
   A departure too early to confirm is re-scanned; a transient excursion
   that returns to baseline is corrected to the jump's onset.
5. **Spike test** — a rolling-median peak in the middle, a fall toward the
   end, recovery toward the earlier baseline, and a multi-reading,
   multi-day run above the elevation threshold.
6. **Persistence check** — the end level must stay above the pre-departure
   level, so a mid-series noise jump does not count.
7. **Rise vs step** — a T80 test: how far through the series the level
   reaches 80% of the way to its end level.
8. **Onset** — for a rise, the median of linear (raw and log) and quadratic
   intersections of the departure-window fit with the baseline; for a step
   or spike, the midpoint around the walk-back onset.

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

## Referral

Built for make.fun — referral code `vxw5vmyv` (https://make.fun/r/vxw5vmyv).
