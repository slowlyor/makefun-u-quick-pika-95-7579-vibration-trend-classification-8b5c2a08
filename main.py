"""Vibration Trend Classification and Onset Estimation.

Reads a UTF-8 JSON line from each .in file in MAKEFUN_INPUT_DIR
(default /input) and writes a UTF-8 JSON line to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output), same stem.

Input keys: timestamps, values (equal-length arrays, 4..30000 elements).
Output keys: label, onset_time (onset_time is a number within the input time
range for a change, else null).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Python 3.13, standard library only.
"""
import json
import math
import os


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def detect_active(t, v):
    """Boolean list: True for active (non-floor) readings.

    Peels multiplicative gaps in the sorted values (ratio >= 1.45, up to 3
    iterations). A split is accepted when the lower cluster's max is <= 0.25
    absolute, or when the ratio is >= 4 and the two clusters are interleaved
    in time with the lower median < 0.3x and lower max < 0.6x the upper
    median/max. Guards: >= 3 lower and >= 5 upper readings. The highest
    valid floor boundary is tried first, so a lone glitch value sitting
    between the floor and the baseline cannot steal the split.
    """
    n = len(v)
    active = [True] * n
    for _ in range(3):
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 8:
            break
        vals = sorted(v[i] for i in idx)
        gaps = []
        for j in range(len(vals) - 1):
            if vals[j] > 0:
                r = vals[j + 1] / vals[j]
                if r >= 1.45:
                    gaps.append((vals[j], r, j))
        if not gaps:
            break
        peeled = False
        floor_gaps = sorted([g for g in gaps if g[0] <= 0.25],
                            key=lambda g: g[0], reverse=True)
        for lo_max, ratio, j in floor_gaps:
            lo_vals = vals[:j + 1]
            hi_vals = vals[j + 1:]
            if len(lo_vals) >= 3 and len(hi_vals) >= 5:
                for i in idx:
                    if v[i] <= lo_max:
                        active[i] = False
                peeled = True
                break
        if peeled:
            continue
        best = None
        for lo_max, ratio, j in gaps:
            if ratio >= 4.0 and (best is None or ratio > best[1]):
                best = (lo_max, ratio, j)
        if best is None:
            break
        lo_max, ratio, j = best
        lo_vals = vals[:j + 1]
        hi_vals = vals[j + 1:]
        if len(lo_vals) < 3 or len(hi_vals) < 5:
            break
        lo_times = sorted(t[i] for i in idx if v[i] <= lo_max)
        hi_times = sorted(t[i] for i in idx if v[i] > lo_max)

        def inter_frac(a_times, b_times):
            if not a_times or not b_times:
                return 0.0
            cnt = sum(1 for x in a_times if b_times[0] < x < b_times[-1])
            return cnt / len(a_times)

        f_lo = inter_frac(lo_times, hi_times)
        f_hi = inter_frac(hi_times, lo_times)
        lo_med = med(lo_vals)
        hi_med = med(hi_vals)
        accept = (f_lo >= 0.5 and f_hi >= 0.3
                  and lo_med < 0.3 * hi_med and lo_max < 0.6 * hi_med)
        if not accept:
            break
        for i in idx:
            if v[i] <= lo_max:
                active[i] = False
    return active


def sigma_from_diffs(y):
    """Robust log-noise sigma from the MAD of first differences / sqrt(2)."""
    if len(y) < 3:
        return 0.02
    d = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    m = med(d)
    mad = med([abs(x - m) for x in d])
    return max(0.02, 1.4826 * mad / math.sqrt(2.0))


def flag_glitches(y, sigma):
    """Boolean list: True = isolated sensor glitch.

    A reading deviating > max(0.8, 8*sigma) in log space from the median of
    its +-4 neighbours is a glitch, provided at least one adjacent neighbour
    is near that median (protects step edges and steep rises; a 2-reading
    transient still gets flagged, as the neighbour on the baseline side is
    near the median).
    """
    n = len(y)
    gl = [False] * n
    thr = max(0.8, 8.0 * sigma)
    near_tol = max(0.25, 2.5 * sigma)
    for i in range(n):
        nb = [y[j] for j in range(max(0, i - 4), min(n, i + 5)) if j != i]
        if len(nb) < 3:
            continue
        m = med(nb)
        if abs(y[i] - m) > thr:
            adj = []
            if i > 0:
                adj.append(y[i - 1])
            if i < n - 1:
                adj.append(y[i + 1])
            if any(abs(a - m) <= near_tol for a in adj):
                gl[i] = True
    return gl


def linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, my, 0.0, 0.0
    slope = sum((x - mx) * (v - my) for x, v in zip(xs, ys)) / den
    inter = my - slope * mx
    resid = math.sqrt(sum((v - (inter + slope * x)) ** 2 for x, v in zip(xs, ys)) / n)
    se_slope = resid / math.sqrt(den) if den > 0 else 0.0
    return slope, inter, resid, se_slope


def quadfit(xs, ys):
    """Least-squares quadratic; returns (a, b, c) for a*x^2+b*x+c, or None."""
    n = len(xs)
    if n < 6:
        return None
    mx = sum(xs) / n
    sc = max(1e-9, (max(xs) - min(xs)) / 2.0)
    u = [(x - mx) / sc for x in xs]
    S = [0.0] * 9
    T = [0.0] * 3
    for ui, yi in zip(u, ys):
        p = [1.0, ui, ui * ui]
        for i in range(3):
            T[i] += p[i] * yi
            for j in range(3):
                S[i * 3 + j] += p[i] * p[j]
    A = [[S[0], S[1], S[2]], [S[3], S[4], S[5]], [S[6], S[7], S[8]]]

    def det3(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))

    det = det3(A)
    if abs(det) < 1e-12:
        return None
    c0 = det3([[T[0], A[0][1], A[0][2]], [T[1], A[1][1], A[1][2]], [T[2], A[2][1], A[2][2]]]) / det
    c1 = det3([[A[0][0], T[0], A[0][2]], [A[1][0], T[1], A[1][2]], [A[2][0], T[2], A[2][2]]]) / det
    c2 = det3([[A[0][0], A[0][1], T[0]], [A[1][0], A[1][1], T[1]], [A[2][0], A[2][1], T[2]]]) / det
    a = c2 / (sc * sc)
    b = c1 / sc - 2.0 * c2 * mx / (sc * sc)
    c = c0 - c1 * mx / sc + c2 * mx * mx / (sc * sc)
    return a, b, c


def rolling_med(yc, i, w=2):
    lo = max(0, i - w)
    hi = min(len(yc), i + w + 1)
    return med(yc[lo:hi])


def sustained_departure(yc, thr, start=2):
    """First index whose 5-reading rolling median exceeds thr and the median of
    the next 20 readings also exceeds thr (guards against AR-noise excursions)."""
    n = len(yc)
    for i in range(start, n - 2):
        if rolling_med(yc, i) > thr:
            nxt = yc[i:min(n, i + 20)]
            if len(nxt) >= 5 and med(nxt) > thr:
                return i
    return None


def classify(t, v):
    active = detect_active(t, v)
    ta = [t[k] for k in range(len(t)) if active[k]]
    va = [v[k] for k in range(len(v)) if active[k]]
    n_act = len(ta)
    if n_act == 0:
        return "insufficient_data", None
    if n_act < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    y = [math.log(x) for x in va]
    sigma = sigma_from_diffs(y)
    gl = flag_glitches(y, sigma)
    clean_to_active = [k for k in range(n_act) if not gl[k]]
    tc = [ta[k] for k in clean_to_active]
    yc = [y[k] for k in clean_to_active]
    n = len(tc)
    if n < 15:
        return "insufficient_data", None
    B = 8
    per = max(1, n // B)
    M, MT = [], []
    for b in range(B):
        chunk = yc[b * per:(b + 1) * per] if b < B - 1 else yc[b * per:]
        tchunk = tc[b * per:(b + 1) * per] if b < B - 1 else tc[b * per:]
        if chunk:
            M.append(med(chunk))
            MT.append(med(tchunk))
    # baseline: trimmed median of the first 25% and the lowest of the first 3 bins
    K = max(12, n // 4)
    first = sorted(yc[:K])
    base1 = med(first[:max(1, int(len(first) * 0.75))])
    base2 = min(M[:3])
    base0 = med([base1, base2])
    end = med(M[-2:])
    se_bin = sigma / math.sqrt(max(1, per))
    T_change = max(0.14, 4.0 * se_bin)
    T_jump = max(0.14, 3.5 * sigma / math.sqrt(6.0))
    W, WP = 6, 20
    best_k, best_jump, best_pre = None, 0.0, 0.0
    for k in range(6, n - 6):
        pre = med(yc[max(0, k - WP):k])
        post = med(yc[k:k + W])
        j = post - pre
        if j > best_jump:
            best_jump, best_k, best_pre = j, k, pre
    # sustained jump: the level must stay elevated for the next 15 readings too
    jump_ok = False
    if best_k is not None and best_jump > T_jump:
        nxt = yc[best_k:min(n, best_k + 15)]
        if len(nxt) >= 5 and med(nxt) - best_pre > T_jump:
            jump_ok = True
        else:
            # spike pattern: a real elevation that recovers within ~15
            # readings (the sustained check is for steps, not spikes)
            late_w = yc[min(n, best_k + 10):min(n, best_k + 20)]
            if len(late_w) >= 5 and med(late_w) - best_pre < T_change:
                jump_ok = True
    slope, inter, resid, _ = linfit(MT, M)
    total = slope * (MT[-1] - MT[0])
    gradual = total > 0.25 and resid < 0.4 * abs(total)
    thr_e = base0 + max(0.18, 2.5 * sigma)

    def rule_c():
        """Rule C: a clear upward departure only at the very end, with 2-5
        elevated active readings, and the last active time minus the midpoint
        between the last pre-departure active time and the first elevated
        tail active time is < 7 days. Full active timestamps (glitches kept)
        are used for the time calculation."""
        last_below = None
        for i in range(n - 1, -1, -1):
            if yc[i] <= thr_e:
                last_below = i
                break
        if last_below is None:
            return False
        tail = yc[last_below + 1:]
        if not (2 <= len(tail) <= 5):
            return False
        if any(v <= thr_e for v in tail):
            return False
        # the level just before the tail must be at baseline (not a return
        # to an earlier high regime or a restart transient)
        pre_tail = yc[max(0, last_below - 9):last_below + 1]
        if pre_tail and med(pre_tail) > thr_e:
            return False
        last_pre_active = ta[clean_to_active[last_below]]
        first_tail_active = ta[clean_to_active[last_below + 1]]
        midpoint = 0.5 * (last_pre_active + first_tail_active)
        return (ta[-1] - midpoint) < 7.0

    def no_change_or_c():
        return ("insufficient_data", None) if rule_c() else ("no_change", None)

    # change detection: changepoint scan or gradual trend
    if not (jump_ok or gradual):
        return no_change_or_c()
    dep_idx = sustained_departure(yc, base0 + T_change)
    onset_idx = None
    if jump_ok and best_k is not None:
        post_med = med(yc[best_k:min(n, best_k + 6)])
        mid = 0.5 * (best_pre + post_med)
        i = best_k
        while i > 0 and yc[i - 1] > mid:
            i -= 1
        onset_idx = i
    if dep_idx is None:
        if onset_idx is not None:
            dep_idx = onset_idx
        else:
            return no_change_or_c()
    # confirmation: >=6 readings before onset spanning >=10d, >=6 at/after
    # onset spanning >=12d. A departure too early to confirm is a noise
    # excursion on a low early block; look for the next departure instead.
    while dep_idx is not None and (
            dep_idx < 6 or (tc[dep_idx - 1] - tc[0]) < 10.0
            or (n - dep_idx) < 6 or (tc[-1] - tc[dep_idx]) < 12.0):
        nxt = sustained_departure(yc, base0 + T_change, start=dep_idx + 1)
        if nxt is None:
            break
        dep_idx = nxt
    if dep_idx is not None and (
            dep_idx < 6 or (tc[dep_idx - 1] - tc[0]) < 10.0
            or (n - dep_idx) < 6 or (tc[-1] - tc[dep_idx]) < 12.0):
        return no_change_or_c()
    # transient-departure fix: if the jump's walk-back onset is much later
    # than the sustained departure and the level between them sat back at
    # baseline, the early departure was a noise excursion; move it to the
    # jump's onset.
    if onset_idx is not None and onset_idx > dep_idx:
        seg = yc[dep_idx:onset_idx]
        if seg and med(seg) < base0 + T_change:
            dep_idx = onset_idx
    base_pre = med(yc[:dep_idx]) if dep_idx >= 6 else base0
    end_level = med(yc[-max(5, n // 5):])
    # spike test: peak in the middle (rolling-median peak, which a short
    # spike survives better than a wide bin median), a fall toward the end,
    # recovery toward the earlier baseline, and a multi-reading multi-day
    # run above thr_e
    spike = False
    roll = [rolling_med(yc, i) for i in range(n)]
    lo_i = max(1, n // 8)
    hi_i = min(n - 1, n - n // 8)
    peak_roll = max(roll[lo_i:hi_i]) if hi_i > lo_i else max(roll)
    fall = peak_roll - end
    if (fall > 0.25 and peak_roll - base_pre > 0.30
            and fall / max(1e-9, peak_roll - base_pre) > 0.5
            and end - base_pre < 0.35):
        # longest run of consecutive readings above thr_e
        best_run, best_span = 0, 0.0
        run, run_start = 0, 0
        for i in range(n):
            if yc[i] > thr_e:
                if run == 0:
                    run_start = i
                run += 1
                if run > best_run:
                    best_run = run
                    best_span = tc[i] - tc[run_start]
            else:
                run = 0
        if best_run >= 4 and best_span >= 2.5:
            spike = True
    if spike:
        oi = onset_idx if onset_idx is not None else dep_idx
        onset = 0.5 * (tc[oi - 1] + tc[oi]) if oi > 0 else tc[0]
        return "spike_recovery", onset
    # persistence check: the end level must stay above the pre-departure
    # level (a mid-series noise jump that does not persist fails here)
    if end_level - base_pre < max(0.12, T_change * 0.85):
        return no_change_or_c()
    # rise vs step: T80 test on the binned profile
    dep_time = tc[dep_idx]
    end_time = tc[-1]
    t80_level = base_pre + 0.8 * (end_level - base_pre)
    t80 = None
    for i in range(n):
        if rolling_med(yc, i) > t80_level:
            nxt = yc[i:min(n, i + 5)]
            if len(nxt) >= 3 and med(nxt) > t80_level:
                t80 = tc[i]
                break
    is_rise = False
    if t80 is not None and end_time > dep_time:
        frac = (t80 - dep_time) / (end_time - dep_time)
        if frac > 0.40:
            is_rise = True
        elif frac > 0.30:
            seg_after = [v for tt, v in zip(tc, yc) if t80 <= tt <= t80 + 0.25 * (end_time - t80)]
            tail = yc[-max(5, n // 5):]
            if seg_after and tail:
                se_pr = sigma / math.sqrt(max(1, min(len(seg_after), len(tail))))
                if med(tail) - med(seg_after) > max(0.04, 2.0 * se_pr):
                    is_rise = True
    if is_rise:
        label = "sustained_rise"
        # onset: pick the better of the 1.4x / 1.2x departure windows by slope score
        best_win = None
        windows = []
        for mult in (1.4, 1.2):
            fs = sustained_departure(yc, base0 + math.log(mult))
            if fs is None:
                continue
            fend = min(n, fs + 12)
            if fend - fs < 5:
                continue
            xs = tc[fs:fend]
            yl = yc[fs:fend]
            sl, ic, rs, se_sl = linfit(xs, yl)
            win_rise = med(yl[-3:]) - med(yl[:3])
            score = (sl / se_sl) if se_sl > 0 else 0.0
            windows.append((score, fs, fend, win_rise, sl))
            if win_rise > 0.08 and sl > 0:
                if best_win is None or score > best_win[0]:
                    best_win = (score, fs, fend)
        if best_win is None:
            # no window passed the rise gate: use the best positive-slope
            # window for an intersection instead of the raw departure point
            pos = [w for w in windows if w[4] > 0]
            if pos:
                best_win = max(pos, key=lambda w: w[0])[:3]
            else:
                fs = sustained_departure(yc, base0 + math.log(1.2))
                if fs is None:
                    fs = sustained_departure(yc, base0 + math.log(1.4))
                if fs is None:
                    fs = dep_idx
                onset = 0.5 * (tc[fs - 1] + tc[fs]) if fs > 0 else tc[0]
                return label, onset
        _, fs, fend = best_win
        base_fit = med(yc[:fs]) if fs >= 8 else base_pre
        xs = tc[fs:fend]
        yl = yc[fs:fend]
        ys = [math.exp(v) for v in yl]
        base_raw = math.exp(base_fit)
        cands = []
        lin_cands = []
        for vals, bval in ((ys, base_raw), (yl, base_fit)):
            sl, ic, _, _ = linfit(xs, vals)
            if sl <= 0:
                continue
            r = (bval - ic) / sl
            if tc[fs] - 30.0 <= r <= tc[fs]:
                lin_cands.append(r)
        cands.extend(lin_cands)
        # quadratic candidates only refine a linear estimate; on their own
        # (flat window) their roots are unstable, so ignore them then.
        if lin_cands:
            for vals, bval in ((yl, base_fit), (ys, base_raw)):
                q = quadfit(xs, vals)
                if q is None:
                    continue
                a, b, c = q
                if abs(a) <= 1e-12:
                    continue
                disc = b * b - 4 * a * (c - bval)
                if disc < 0:
                    continue
                sq = math.sqrt(disc)
                for r in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)):
                    if tc[fs] - 30.0 <= r <= tc[fs]:
                        cands.append(r)
                        break
        if cands:
            onset = med(cands)
        else:
            onset = 0.5 * (tc[fs - 1] + tc[fs]) if fs > 0 else tc[0]
        onset = min(max(onset, tc[0]), tc[fs])
        return label, onset
    label = "step_stable"
    # the step onset is the walk-back from the max jump, but if that walk-back
    # lands far after the sustained departure (the max jump was a later noise
    # excursion), trust the departure instead
    oi = onset_idx if onset_idx is not None else dep_idx
    if oi is not None and tc[oi] - tc[dep_idx] > 10.0:
        oi = dep_idx
    onset = 0.5 * (tc[oi - 1] + tc[oi]) if oi is not None and oi > 0 else (0.5 * (tc[dep_idx - 1] + tc[dep_idx]) if dep_idx > 0 else tc[0])
    return label, onset


def solve_one(data):
    """Classify one case dict; never raises on degenerate input."""
    try:
        t = [float(x) for x in data.get("timestamps", [])]
        v = [float(x) for x in data.get("values", [])]
    except (TypeError, ValueError):
        return "insufficient_data", None
    if len(t) != len(v) or len(t) < 4:
        return "insufficient_data", None
    if any((not math.isfinite(x)) or x <= 0.0 for x in v):
        return "insufficient_data", None
    if any(not math.isfinite(x) for x in t):
        return "insufficient_data", None
    try:
        label, onset = classify(t, v)
    except Exception:
        return "no_change", None
    if onset is not None:
        onset = round(float(onset), 4)
        onset = min(max(onset, t[0]), t[-1])
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.readline())
        except Exception:
            data = {}
        label, onset = solve_one(data)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
