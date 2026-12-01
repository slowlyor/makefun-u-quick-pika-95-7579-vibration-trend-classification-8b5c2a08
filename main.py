"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file (timestamps / values), writes one JSON
line {"label": ..., "onset_time": ...} per matching .out file.

Method (log space, amplitudes are positive and multiplicative):
  1. Split off low "floor" readings logged during inactive periods: the
     lowest cluster of log-values separated by a large gap from the rest.
  2. Drop isolated sensor glitches (a point far from both neighbours).
  3. Apply the insufficient-data rules (active count / active span /
     tail-only departure) exactly as stated in the brief.
  4. Search change points with prefix sums (O(n)): a step model (two
     constants) and a hinge model (constant, then linear rise).  A step
     must be abrupt (short 25%-75% transition); a rise must keep rising
     to the end.  A spike is an elevated run that later recovers to the
     earlier baseline.  Otherwise no_change.
Only the Python standard library is used; everything is deterministic.
"""

import json
import math
import os
import sys


LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def med_slice(vals, lo, hi):
    """Median of vals[lo:hi] (clamped); None when empty."""
    lo = max(0, lo)
    hi = min(len(vals), hi)
    if lo >= hi:
        return None
    return median(vals[lo:hi])


def split_floor(t, y):
    """Return the indices of active (non-floor) readings.

    Floor readings are the lowest cluster of log-values, separated from
    the operating level by a large gap.  The cluster must look like a
    floor (several readings and/or a very large gap), not like the lower
    level of a genuine step (which is confined to one part of the run).
    """
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    # The floor is the lowest cluster, separated from the operating level
    # by the largest gap in the sorted log-values.  (The floor level
    # itself can drift, so its own internal gaps may exceed the split
    # threshold; the largest gap is the floor/active boundary.)
    gap_at = -1
    gap = 0.0
    for i in range(n - 1):
        g = sy[i + 1] - sy[i]
        if g > gap:
            gap = g
            gap_at = i
    if gap_at < 0 or gap < 0.40:
        return list(range(n))
    floor_idx = order[:gap_at + 1]
    if len(floor_idx) < 3:
        return list(range(n))
    ft = [t[i] for i in floor_idx]
    span = t[-1] - t[0]
    recurs = min(ft) <= t[0] + 0.25 * span and max(ft) >= t[-1] - 0.25 * span
    if recurs or gap >= 1.0:
        keep = set(floor_idx)
        return [i for i in range(n) if i not in keep]
    return list(range(n))


def drop_glitches(t, y):
    """Drop isolated points far from the medians on both sides."""
    n = len(y)
    if n < 5:
        return list(range(n))
    keep = []
    for i in range(n):
        left = med_slice(y, i - 3, i)
        right = med_slice(y, i + 1, i + 4)
        bad = False
        if left is not None and right is not None:
            if abs(left - right) < 0.5 and abs(y[i] - left) > 0.9 \
                    and abs(y[i] - right) > 0.9:
                bad = True
        elif left is not None:
            if abs(y[i] - left) > 1.2:
                bad = True
        elif right is not None:
            if abs(y[i] - right) > 1.2:
                bad = True
        if not bad:
            keep.append(i)
    return keep


def noise_sigma(y):
    """Robust noise scale from successive differences (log space)."""
    if len(y) < 3:
        return 0.1
    d = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    return max(0.02, 1.4826 * median(d) / math.sqrt(2.0))


def prefix_sums(t, y):
    n = len(y)
    p1 = [0.0] * (n + 1)
    p2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    for i in range(n):
        p1[i + 1] = p1[i] + y[i]
        p2[i + 1] = p2[i] + y[i] * y[i]
        pt[i + 1] = pt[i] + t[i]
        pt2[i + 1] = pt2[i] + t[i] * t[i]
        pty[i + 1] = pty[i] + t[i] * y[i]
    return p1, p2, pt, pt2, pty


def seg_sse(p1, p2, a, b):
    """SSE of the best constant fit on [a, b)."""
    m = b - a
    if m <= 0:
        return 0.0
    s = p1[b] - p1[a]
    ss = p2[b] - p2[a]
    v = ss - s * s / m
    return v if v > 0.0 else 0.0


def best_models(t, y):
    """Best step split and best hinge split by L2 SSE (prefix sums)."""
    n = len(y)
    p1, p2, pt, pt2, pty = prefix_sums(t, y)
    sse0 = seg_sse(p1, p2, 0, n)
    best_step = None  # (sse, k)
    best_hinge = None  # (sse, k, slope, intercept_at_k)
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[k] < 14.0:
            continue
        sse_step = seg_sse(p1, p2, 0, k) + seg_sse(p1, p2, k, n)
        if best_step is None or sse_step < best_step[0]:
            best_step = (sse_step, k)
        # hinge: constant before k, linear in (t - t[k]) from k on
        m2 = n - k
        sy = p1[n] - p1[k]
        st = pt[n] - pt[k] - m2 * t[k]
        st2 = (pt2[n] - pt2[k]) - 2.0 * t[k] * (pt[n] - pt[k]) \
            + m2 * t[k] * t[k]
        sty = (pty[n] - pty[k]) - t[k] * sy
        syy = p2[n] - p2[k]
        den = st2 - st * st / m2
        if den <= 1e-12:
            continue
        b = (sty - st * sy / m2) / den
        a = (sy - b * st) / m2
        sse_post = syy - a * sy - b * sty
        if sse_post < 0.0:
            sse_post = 0.0
        sse_h = seg_sse(p1, p2, 0, k) + sse_post
        if best_hinge is None or sse_h < best_hinge[0]:
            best_hinge = (sse_h, k, b, a)
    return sse0, best_step, best_hinge


def smooth3(y):
    out = []
    n = len(y)
    for i in range(n):
        out.append(median(y[max(0, i - 1):min(n, i + 2)]))
    return out


def transition_width(t, ys, pre, post, k):
    """Time for the smoothed series to go from 25% to 75% of a shift,
    measured around the candidate split k (not from the series start,
    where noise alone can cross the 25% level long before the change)."""
    delta = post - pre
    if delta == 0:
        return 0.0
    lo_v = pre + 0.25 * delta
    hi_v = pre + 0.75 * delta
    j_hi = None
    for i in range(k, len(ys)):
        if ys[i] >= hi_v:
            j_hi = i
            break
    if j_hi is None:
        return float("inf")
    j_lo = None
    for i in range(k, -1, -1):
        if ys[i] <= lo_v:
            j_lo = i
            break
    if j_lo is None:
        return float("inf")
    return t[j_hi] - t[j_lo]


def kink_onset(t, ys, hinge_k):
    """Refine a rise onset: where the local slope jumps the most.

    A rise that accelerates (or a baseline that drifts slowly before the
    true rise starts) pulls a plain hinge fit early.  The point of the
    biggest sustained slope increase, over +-10 day windows, is the
    departure point.  Returns a time, or None when no clear kink exists.
    """
    n = len(t)
    if n < 12:
        return None
    # prefix sums over the smoothed series for windowed least squares
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    for i in range(n):
        pt[i + 1] = pt[i] + t[i]
        pt2[i + 1] = pt2[i] + t[i] * t[i]
        py[i + 1] = py[i] + ys[i]
        pty[i + 1] = pty[i] + t[i] * ys[i]

    def win_slope(a, b):
        m = b - a
        if m < 4:
            return None
        st = pt[b] - pt[a]
        st2 = pt2[b] - pt2[a]
        sy = py[b] - py[a]
        sty = pty[b] - pty[a]
        den = st2 - st * st / m
        if den <= 1e-9:
            return None
        return (sty - st * sy / m) / den

    best = None
    for i in range(n):
        if t[i] - t[0] < 10.0 or t[-1] - t[i] < 14.0:
            continue
        lo = i
        while lo > 0 and t[i] - t[lo - 1] <= 10.0:
            lo -= 1
        hi = i
        while hi < n and t[hi] - t[i] <= 10.0:
            hi += 1
        if t[i] - t[lo] < 5.0 or t[hi - 1] - t[i] < 5.0:
            continue
        sb = win_slope(lo, i + 1)
        sa = win_slope(i, hi)
        if sb is None or sa is None:
            continue
        diff = sa - sb
        if best is None or diff > best[0]:
            best = (diff, sa, i)
    if best is None:
        return None
    diff, sa, i = best
    if sa >= 0.01 and diff >= max(0.012, 0.5 * sa):
        return 0.5 * (t[i - 1] + t[i]) if i > 0 else t[0]
    return None


def classify(t_all, v_all):
    n_all = len(t_all)
    if n_all < 4:
        return "insufficient_data", None
    y_all = [math.log(v) if v > 0 else -30.0 for v in v_all]

    act = split_floor(t_all, y_all)
    t_act = [t_all[i] for i in act]
    # Rules A and B use active readings, glitches included.
    if len(t_act) < 15 or (t_act[-1] - t_act[0]) < 14.0:
        return "insufficient_data", None

    keep = drop_glitches(t_act, [y_all[i] for i in act])
    t = [t_act[i] for i in keep]
    y = [y_all[act[i]] for i in keep]
    n = len(y)
    if n < 15 or (t[-1] - t[0]) < 14.0:
        return "insufficient_data", None

    sig = noise_sigma(y)
    ys = smooth3(y)
    sse0, best_step, best_hinge = best_models(t, y)

    # --- spike candidate (checked first: a spike's post segment can
    # look like a small step, but it recovers to the earlier baseline) --
    base = median(y)
    thr = base + max(0.22, 3.0 * sig)
    elev = [v >= thr for v in ys]
    i = 0
    while i < n:
        if not elev[i]:
            i += 1
            continue
        j = i
        while j < n and elev[j]:
            j += 1
        # elevated run [i, j)
        run_span = t[j - 1] - t[i]
        run_n = j - i
        peak = max(ys[i:j])
        pre_n = i
        post_n = n - j
        if run_span >= 2.5 and run_n >= 4 \
                and pre_n >= 6 and (t[i - 1] - t[0]) >= 10.0 \
                and post_n >= 4 and (t[-1] - t[i]) >= 14.0:
            pre_med = median(y[:i])
            post_med = median(y[j:])
            run_med = median(y[i:j])
            if peak >= pre_med + max(0.35, 5.0 * sig) \
                    and run_med >= pre_med + max(0.25, 3.0 * sig) \
                    and abs(post_med - pre_med) <= 0.25:
                onset = 0.5 * (t[i - 1] + t[i]) if i > 0 else t[0]
                return "spike_recovery", onset
        i = j

    # --- step candidate -------------------------------------------------
    step = None
    if best_step is not None:
        sse_s, k = best_step
        pre = median(y[:k])
        post = median(y[k:])
        delta = post - pre
        if delta >= max(0.15, 6.0 * sig / math.sqrt(min(k, n - k))):
            width = transition_width(t, ys, pre, post, k)
            span = t[-1] - t[0]
            if width <= max(10.0, 0.15 * span):
                # post level must be stable, not still climbing away
                post_t = t[k:]
                post_y = y[k:]
                m = len(post_y)
                first_third = median(post_y[:max(1, m // 3)])
                last_third = median(post_y[-(max(1, m // 3)):])
                step = (k, pre, post, delta, last_third - first_third)

    # --- hinge / sustained-rise candidate -------------------------------
    rise = None
    if best_hinge is not None:
        sse_h, k, b, a = best_hinge
        pre = median(y[:k])
        post_span = t[-1] - t[k]
        total = b * post_span
        end_level = median(y[-max(1, (n - k) // 3):])
        if b >= 0.0008 and total >= 0.30 and (end_level - pre) >= 0.25 \
                and sse0 > 0 and (sse0 - sse_h) / sse0 >= 0.10:
            rise = (k, pre, b, total)

    # A step whose post segment keeps climbing is a rise, not a step.
    if step is not None and step[4] >= 0.30 and rise is not None:
        k = step[0]
        onset = kink_onset(t, ys, k)
        if onset is None:
            onset = 0.5 * (t[k - 1] + t[k]) if k > 0 else t[0]
        return "sustained_rise", onset
    if rise is not None:
        # prefer the rise when it fits clearly better than the step
        if step is None or best_hinge[0] < 0.90 * best_step[0]:
            k = rise[0]
            onset = kink_onset(t, ys, k)
            if onset is None:
                onset = 0.5 * (t[k - 1] + t[k]) if k > 0 else t[0]
            return "sustained_rise", onset
    if step is not None:
        k, pre, post, delta, _drift = step
        mid = pre + 0.5 * delta
        j = None
        for i in range(k, n):
            if ys[i] >= mid:
                j = i
                break
        if j is None:
            j = k
        onset = 0.5 * (t[j - 1] + t[j]) if j > 0 else t[0]
        return "step_stable", onset

    # --- rule C: clear upward departure only at the very end -----------
    # The tail is judged against the readings just before it, not the
    # series median, so a steady rise is not mistaken for a tail jump.
    for tail_n in (2, 3, 4, 5):
        if n - tail_n < 6:
            continue
        tail = y[n - tail_n:]
        cut = t[n - tail_n - 1]
        win = [y[j] for j in range(n - tail_n) if t[j] >= cut - 21.0]
        base_med = median(win) if len(win) >= 6 else median(y[:n - tail_n])
        if median(tail) < base_med + max(0.30, 4.0 * sig):
            continue
        # times from the full active set (glitches included)
        first_tail_t = t_act[-tail_n]
        last_pre_t = t_act[-tail_n - 1]
        mid = 0.5 * (last_pre_t + first_tail_t)
        if t_act[-1] - mid < 7.0:
            # a restart transient right after a long gap is not a C case
            gap_before = first_tail_t - last_pre_t
            if gap_before < 10.0:
                return "insufficient_data", None
    return "no_change", None


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.loads(f.read().strip())
        ts = data.get("timestamps")
        vs = data.get("values")
        if ts is None or vs is None:
            keys = list(data.keys())
            ts = data[keys[0]]
            vs = data[keys[1]]
        t = [float(x) for x in ts]
        v = [float(x) for x in vs]
        label, onset = classify(t, v)
        if label not in ("sustained_rise", "step_stable", "spike_recovery"):
            onset = None
        if onset is not None:
            onset = min(max(onset, t[0]), t[-1])
    except Exception:
        label, onset = "no_change", None
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
