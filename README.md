# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20 in USDC).

`main.py` (Python 3.13, standard library only, deterministic) reads one
`.in` file per case — a JSON line with `timestamps` (elapsed days) and
`values` (positive amplitudes) — and writes one `.out` JSON line with
`label` and `onset_time`.

Method, in log space (amplitudes are multiplicative):

1. Split off low "floor" readings logged during inactive periods: the
   lowest cluster of log-values, separated by the largest gap.
2. Drop isolated sensor glitches (a point far from both neighbours).
3. Apply the brief's insufficient-data rules (active count, active span,
   tail-only departure).
4. Search change points with prefix sums: a step model (two constants)
   and a hinge model (constant, then linear rise). A step must be abrupt
   (short 25%-75% transition around the split); a rise must keep rising
   to the end, with onset refined to the point of the biggest sustained
   slope increase. A spike is an elevated run that later recovers to the
   earlier baseline. Otherwise `no_change`.

Local grade: 8/8 public examples pass (100/100 points).

Referral: https://make.fun/r/vxw5vmyv
