"""Vibration Trend Classification and Onset Estimation (v2).

Reads a UTF-8 JSON line from each .in file in MAKEFUN_INPUT_DIR
(default /input) and writes a UTF-8 JSON line to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output), same stem.

Input keys: timestamps, values (equal-length arrays, 4..30000 elements).
Output keys: label, onset_time (a number within the input time range for a
change, else null).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Python 3.13, standard library only.

Method (all in log space):
  1. Active/floor detection: low inactive (floor) readings are peeled only
     when the low cluster is bracketed in time by active readings (a true
     inactive interval) or is a short low run at the very start; a genuine
     low baseline before a step is never peeled.
  2. Glitches are winsorised to the neighbour median (step edges protected),
     so confirmation counts stay in active-reading coordinates.
  3. Model selection by least squares on prefix sums: constant (no change)
     vs constant/constant (step) vs constant/linear (rise) vs
     constant/constant/constant (spike), with a BIC-style penalty and
     magnitude gates, plus the brief's confirmation constraints
     (>=6 readings before onset spanning >=10d, >=7 at/after onset
     spanning >=14d).
  4. Onsets: step/spike from the fitted split with a walk-back to the ramp
     start; rise from the intersection of the fitted post-onset line (or
     quadratic, when it fits clearly better) with the pre-change level.
  5. Rule C (tail-only departure) with the brief's exclusions: a return to
     an earlier high regime or a decaying restart transient after a gap
     does not trigger it.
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
    iterations). A low cluster is peeled as floor only when it is bracketed
    in time by active readings (>= 3 active readings before its first time
    and >= 3 after its last time: a genuine inactive interval), or when it
    is a short low run at the very start of the series (span < 25% of the
    total span, max <= 0.15 absolute). The second path (ratio >= 4 with the
    clusters interleaved in time and the lower median < 0.3x the upper)
    covers floors that are not tiny in absolute terms. A genuine low
    baseline before a step is never peeled: its readings are not bracketed
    by the higher level and are not interleaved with it.
    """
    n = len(v)
    active = [True] * n
    for _ in range(3):
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 8:
            break
        # Start-prefix floor: a run of tiny readings (<= 0.12 absolute) at
        # the very start, spanning < 30% of the series, followed by readings
        # whose median is >= 2.5x the run's max, is an inactive period that
        # logged floor values before the sensor came up (public dev-7).
        # A genuine low baseline spans the whole pre-step period, so the
        # span cap keeps this from eating a real low baseline.
        total_span0 = t[idx[-1]] - t[idx[0]]
        j = 0
        while j < len(idx) and v[idx[j]] <= 0.12:
            j += 1
        if j >= 3 and j + 5 <= len(idx):
            pre_max = max(v[idx[k]] for k in range(j))
            post_med = med([v[idx[k]] for k in range(j, j + 5)])
            span_pre = t[idx[j - 1]] - t[idx[0]]
            if (post_med >= 2.5 * max(pre_max, 1e-9)
                    and span_pre < 0.30 * total_span0):
                for k in range(j):
                    active[idx[k]] = False
                continue
        vals = sorted(v[i] for i in idx)
        gaps = []
        for j in range(len(vals) - 1):
            if vals[j] > 0:
                r = vals[j + 1] / vals[j]
                if r >= 1.45:
                    gaps.append((vals[j], r, j))
        if not gaps:
            break
        total_span = t[idx[-1]] - t[idx[0]]
        peeled = False
        floor_gaps = sorted([g for g in gaps if g[0] <= 0.25],
                            key=lambda g: g[0], reverse=True)
        for lo_max, ratio, j in floor_gaps:
            lo_vals = vals[:j + 1]
            hi_vals = vals[j + 1:]
            if len(lo_vals) < 3 or len(hi_vals) < 5:
                continue
            lo_times = [t[i] for i in idx if v[i] <= lo_max]
            hi_times = [t[i] for i in idx if v[i] > lo_max]
            lo_min, lo_max_t = min(lo_times), max(lo_times)
            n_hi_before = sum(1 for x in hi_times if x < lo_min)
            n_hi_after = sum(1 for x in hi_times if x > lo_max_t)
            bracketed = n_hi_before >= 3 and n_hi_after >= 3
            at_start = (lo_min <= t[idx[0]] + 1e-9
                        and (lo_max_t - lo_min) < 0.25 * total_span
                        and lo_max <= 0.15)
            # sparse logging: an inactive period logs floor readings far
            # less often than the active sensor logs real readings
            lo_span = max(1e-9, lo_max_t - lo_min)
            hi_span = max(1e-9, max(hi_times) - min(hi_times))
            dens_ratio = (len(lo_times) / lo_span) / (len(hi_times) / hi_span)
            sparse = dens_ratio < 0.25
            # overlapping: active readings exist inside the low cluster's
            # time range (interleaved floor / real readings, as in public
            # dev-7). A genuine low baseline before a step has no active
            # reading before the step, so overlap never fires for it.
            n_hi_inside = sum(1 for x in hi_times if lo_min < x < lo_max_t)
            overlapping = n_hi_inside >= 3
            if bracketed or at_start or sparse or overlapping:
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
    is near that median (protects step edges and steep rises).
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


def winsorise_glitches(y, gl):
    """Replace each glitch value by the median of its +-4 neighbours."""
    n = len(y)
    out = list(y)
    for i in range(n):
        if not gl[i]:
            continue
        nb = [y[j] for j in range(max(0, i - 4), min(n, i + 5)) if j != i]
        if nb:
            out[i] = med(nb)
    return out


class Prefix:
    """Prefix sums for O(1) constant / linear least-squares fits on a slice.

    Times are centred at t0 and values at y0 for numerical stability.
    """

    def __init__(self, tc, yc):
        self.n = len(tc)
        self.t0 = tc[0]
        self.y0 = med(yc)
        ct = [x - self.t0 for x in tc]
        cy = [x - self.y0 for x in yc]
        self.ct = ct
        self.cy = cy
        self.st = [0.0]
        self.stt = [0.0]
        self.sttt = [0.0]
        self.stttt = [0.0]
        self.sy = [0.0]
        self.sty = [0.0]
        self.sttyy = [0.0]
        self.syy = [0.0]
        for a, b in zip(ct, cy):
            self.st.append(self.st[-1] + a)
            self.stt.append(self.stt[-1] + a * a)
            self.sttt.append(self.sttt[-1] + a ** 3)
            self.stttt.append(self.stttt[-1] + a ** 4)
            self.sy.append(self.sy[-1] + b)
            self.sty.append(self.sty[-1] + a * b)
            self.sttyy.append(self.sttyy[-1] + a * a * b)
            self.syy.append(self.syy[-1] + b * b)

    def _s(self, arr, i, j):
        return arr[j] - arr[i]

    def const_sse(self, i, j):
        """SSE of a constant fit on yc[i:j]."""
        m = j - i
        if m <= 0:
            return 0.0
        sy = self._s(self.sy, i, j)
        syy = self._s(self.syy, i, j)
        return max(0.0, syy - sy * sy / m)

    def const_mean(self, i, j):
        m = j - i
        if m <= 0:
            return 0.0
        return self.y0 + self._s(self.sy, i, j) / m

    def lin_fit(self, i, j):
        """(slope, intercept, sse) of a linear fit on yc[i:j]; slope per day.

        Intercept is in centred coordinates: y - y0 = slope*(t - t0) + b.
        """
        m = j - i
        if m < 2:
            return 0.0, 0.0, self.const_sse(i, j)
        st = self._s(self.st, i, j)
        stt = self._s(self.stt, i, j)
        sy = self._s(self.sy, i, j)
        sty = self._s(self.sty, i, j)
        syy = self._s(self.syy, i, j)
        den = m * stt - st * st
        if abs(den) < 1e-12:
            return 0.0, sy / m, max(0.0, syy - sy * sy / m)
        slope = (m * sty - st * sy) / den
        b = (sy - slope * st) / m
        sse = syy - 2 * slope * sty - 2 * b * sy + slope * slope * stt \
            + 2 * slope * b * st + m * b * b
        return slope, b, max(0.0, sse)

    def quad_fit(self, i, j):
        """(a, b, c, sse) of y - y0 = a*u^2 + b*u + c with u = t - t0.

        O(1) via prefix sums of u, u^2, u^3, u^4, u*y, u^2*y. The normal
        equations are solved in centred, scaled coordinates
        w = (u - um)/sc (um the slice mean of u, sc its spread), which
        keeps the 3x3 system well conditioned, then converted back to
        u-coordinates. Returns None when the system is singular.
        """
        m = j - i
        if m < 6:
            return None
        s1 = self._s(self.st, i, j)
        s2 = self._s(self.stt, i, j)
        s3 = self._s(self.sttt, i, j)
        s4 = self._s(self.stttt, i, j)
        sy = self._s(self.sy, i, j)
        suy = self._s(self.sty, i, j)
        su2y = self._s(self.sttyy, i, j)
        syy = self._s(self.syy, i, j)
        um = s1 / m
        # centred moments of u (v = u - um)
        m2 = s2 - s1 * s1 / m
        if m2 <= 1e-12:
            return None
        m3 = s3 - 3 * um * s2 + 2 * m * um ** 3
        m4 = s4 - 4 * um * s3 + 6 * um * um * s2 - 3 * m * um ** 4
        n1 = suy - um * sy
        n2 = su2y - 2 * um * suy + um * um * sy
        sc = math.sqrt(m2 / m)
        if sc <= 1e-12:
            return None
        # scaled moments of w = v / sc (mean 0, variance 1)
        w2 = m
        w3 = m3 / (sc ** 3)
        w4 = m4 / (sc ** 4)
        z1 = n1 / sc
        z2 = n2 / (sc * sc)
        # normal equations in w: [[m,0,w2],[0,w2,w3],[w2,w3,w4]] [C0,C1,C2]
        #   = [sy, z1, z2]
        A = [[float(m), 0.0, float(w2), sy],
             [0.0, float(w2), w3, z1],
             [float(w2), w3, w4, z2]]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(A[r][col]))
            if abs(A[piv][col]) < 1e-12:
                return None
            A[col], A[piv] = A[piv], A[col]
            for r in range(col + 1, 3):
                f = A[r][col] / A[col][col]
                for c in range(col, 4):
                    A[r][c] -= f * A[col][c]
        x = [0.0, 0.0, 0.0]
        for r in (2, 1, 0):
            s = A[r][3] - sum(A[r][c] * x[c] for c in range(r + 1, 3))
            x[r] = s / A[r][r]
        C0, C1, C2 = x
        # y - y0 = C2*w^2 + C1*w + C0, w = (u - um)/sc
        a2 = C2 / (sc * sc)
        b2 = C1 / sc - 2.0 * C2 * um / (sc * sc)
        c2 = C2 * um * um / (sc * sc) - C1 * um / sc + C0
        sse = max(0.0, syy - (C0 * sy + C1 * z1 + C2 * z2))
        return a2, b2, c2, sse


def linfit(xs, ys):
    """Least-squares line; returns (slope, intercept, resid_rms, se_slope)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, my, 0.0, 0.0
    slope = sum((x - mx) * (v - my) for x, v in zip(xs, ys)) / den
    inter = my - slope * mx
    resid = math.sqrt(sum((v - (inter + slope * x)) ** 2
                          for x, v in zip(xs, ys)) / n)
    se_slope = resid / math.sqrt(den) if den > 0 else 0.0
    return slope, inter, resid, se_slope


def binned_slope_test(tc, yc, k):
    """Slope significance on binned medians of the post segment [k, n).

    Bin medians are nearly independent under the correlated (AR) noise that
    makes per-reading slope tests overconfident. Returns
    (slope, tstat, total_rise, end_minus_start) or None.
    """
    m = len(tc) - k
    B = 8 if m >= 32 else (5 if m >= 20 else 3)
    if m < B:
        return None
    per = m // B
    MT, M = [], []
    for b in range(B):
        lo = k + b * per
        hi = k + (b + 1) * per if b < B - 1 else len(tc)
        if hi > lo:
            M.append(med(yc[lo:hi]))
            MT.append(med(tc[lo:hi]))
    if len(M) < 3:
        return None
    slope, inter, resid, se_slope = linfit(MT, M)
    tstat = slope / se_slope if se_slope > 0 else 0.0
    total = slope * (MT[-1] - MT[0])
    # second-to-last bin minus first: the rise must already be present
    # before the final tail (a tail-only bump is rule C, not a rise)
    pre_end = M[-2] - M[0] if len(M) >= 3 else M[-1] - M[0]
    return slope, tstat, total, M[-1] - M[0], pre_end


def rise_onset(tc, yc, P, k, pre_lvl, sigma):
    """Onset of a rise. First a walk-back on a smoothed series locates the
    departure roughly (baseline = the lower of the early-quarter median
    and the pre-kink mean). Then a profile-likelihood kink search refines
    it: constant before the kink, quadratic after (a quadratic post-model
    fits linear, accelerating, two-stage and slowing rises alike), run on
    the smoothed series over a window around the walk-back point and
    refined on the raw series. Returns the midpoint between the last flat
    reading and the first rising one."""
    n = len(tc)
    q = max(12, n // 4)
    pre = min(med(yc[:q]), pre_lvl)
    margin = max(0.02, 0.35 * sigma)
    thr = pre + max(0.15, 2.5 * sigma)
    roll = [med(yc[max(0, i - 2):min(n, i + 3)]) for i in range(n)]
    ci = None
    for i in range(6, n - 4):
        if roll[i] > thr and all(roll[j] > thr
                                for j in range(i + 1, min(n, i + 5))):
            ci = i
            break
    if ci is None:
        return 0.5 * (tc[k - 1] + tc[k]) if k > 0 else tc[0]
    # walk back until the smoothed series sits at baseline: stop when the
    # median of the 3 preceding readings is at baseline. A median (not
    # 3-in-a-row) is used because a single noise bump above the threshold
    # in the pre-onset region would otherwise push the stop days too
    # early, while a single dip cannot stop it too late.
    i = ci
    while i > 3:
        if med(roll[i - 3:i]) <= pre + margin:
            break
        i -= 1
    if i <= 3:
        return 0.5 * (tc[k - 1] + tc[k]) if k > 0 else tc[0]
    o_wb = 0.5 * (tc[i - 1] + tc[i])
    # plateau check: a small STEP before the real rise (a quick jump,
    # then ~10 flat days) is a regime shift, not the rise; the rise
    # proper starts where the sustained climb begins. A slow first stage
    # of a rise has no quick jump, so it does not trigger this.
    if roll[-1] - pre > 0.5 and i - 1 >= 0:
        # a real step is a quick jump between two readings close in time
        # that then persists; a slow rise crossing a sampling gap looks
        # like a jump in reading-index terms but its adjacent readings
        # are days apart, so require the jump between readings <= 2 days
        # apart, and that the level stays up 6+ days later
        jumped = False
        for j in range(max(0, i - 2), min(n - 1, i + 3)):
            if tc[j + 1] - tc[j] <= 2.0 and roll[j + 1] - roll[j] > 0.12:
                j6 = j + 1
                while j6 < n and tc[j6] - tc[i - 1] < 6.0:
                    j6 += 1
                if j6 < n and roll[j6] - roll[i - 1] > 0.12:
                    jumped = True
                break
        j = i
        while j < n and tc[j] - tc[i] < 10.0:
            j += 1
        if jumped and j < n and roll[j] - roll[i] < 0.1:
            for m in range(i, n):
                m2 = m
                while m2 < n and tc[m2] - tc[m] < 10.0:
                    m2 += 1
                if m2 < n and roll[m2] - roll[m] > 0.1:
                    # the scan finds where a 10-day window first clears
                    # the rise, ~10 days before the climb; walk forward
                    # along the plateau (the level just after the step)
                    # to where the climb actually starts
                    plateau_lvl = med(roll[i:min(n, i + 5)])
                    jj = m
                    while jj < n and roll[jj] <= plateau_lvl + 0.08:
                        jj += 1
                    o_wb = 0.5 * (tc[jj - 1] + tc[jj]) if jj > 0 else tc[0]
                    i = jj
                    break
    # quadratic refinement on the full post segment, for accelerating
    # rises only: the walk-back is late on a convex (accelerating) rise
    # because the early slope is near zero, and a quadratic fitted to the
    # whole post segment recovers the onset as its crossing with the
    # baseline. (On a concave / slowing rise the walk-back is already
    # early and the quadratic root overshoots further back, so concave
    # curvature is not corrected this way.) The curvature must be
    # material and the root near the walk-back estimate.
    o_q = None
    PR = Prefix(tc, roll)
    qf = PR.quad_fit(k, n)
    if qf is not None:
        a2, b2, c2, sse_q = qf
        span = tc[-1] - tc[k]
        if a2 > 0 and abs(a2) * span * span > 0.1:
            target = pre - PR.y0
            disc = b2 * b2 - 4 * a2 * (c2 - target)
            if disc >= 0:
                sq = math.sqrt(disc)
                roots = [PR.t0 + r for r in ((-b2 - sq) / (2 * a2),
                                             (-b2 + sq) / (2 * a2))]
                roots = [r for r in roots
                         if o_wb - 15.0 <= r <= o_wb + 5.0]
                if roots:
                    o_q = max(roots)
    if o_q is not None:
        return min(max(o_q, tc[0]), tc[ci])
    return o_wb


def confirmed_split(tc, k):
    """Brief confirmation constraints for a change at split k (first post
    reading): >=6 readings before onset spanning >=10d, >=7 at/after onset
    spanning >=14d."""
    n = len(tc)
    if k < 6 or (n - k) < 7:
        return False
    if tc[k - 1] - tc[0] < 10.0:
        return False
    if tc[-1] - tc[k] < 14.0:
        return False
    return True


def walk_back(yc, tc, k, mid_level):
    """Walk left from split k while readings stay above mid_level (the
    midpoint between the pre and post levels): finds the start of a ramp.
    Returns the first elevated index."""
    i = k
    while i > 0 and yc[i - 1] > mid_level:
        i -= 1
    return i


def earlier_sustained_level(yc, tc, level, before_idx, tol=0.08):
    """True when some sustained stretch entirely before before_idx (a
    10-day window holding at least 6 readings) has a median within tol of
    level: the level is a recurring / earlier regime, not a new plateau."""
    n = len(tc)
    end = min(before_idx, n)
    if end < 6:
        return False
    start = tc[0]
    last_start = tc[end - 1] - 10.0
    s = start
    while s <= last_start:
        win = [yc[i] for i in range(end) if s <= tc[i] <= s + 10.0]
        if len(win) >= 6 and abs(med(win) - level) <= tol:
            return True
        s += 2.0
    return False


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
    yc = winsorise_glitches(y, gl)
    tc = ta
    n = len(tc)
    P = Prefix(tc, yc)
    sse0 = P.const_sse(0, n)
    pen = sigma * sigma * 10.0  # BIC-style penalty per extra param/split

    # ---- step model: constant / constant, best split ----
    best_step = None  # (sse, k, jump)
    for k in range(6, n - 6):
        if not confirmed_split(tc, k):
            continue
        sse = P.const_sse(0, k) + P.const_sse(k, n)
        if best_step is None or sse < best_step[0]:
            pre = P.const_mean(0, k)
            post = P.const_mean(k, n)
            best_step = (sse, k, post - pre)

    # ---- rise model: constant / linear, best split ----
    best_rise = None  # (sse, k, slope, total_rise)
    for k in range(6, n - 6):
        if not confirmed_split(tc, k):
            continue
        slope, _, sse_lin = P.lin_fit(k, n)
        if slope <= 0:
            continue
        sse = P.const_sse(0, k) + sse_lin
        if best_rise is None or sse < best_rise[0]:
            total = slope * (tc[-1] - tc[k])
            best_rise = (sse, k, slope, total)

    # ---- spike model: constant / constant / constant, strided grid ----
    best_spike = None  # (sse, k1, k2, mid_level, pre_level, post_level)
    stride = max(1, n // 150)
    for k1 in range(6, n - 12, stride):
        if tc[k1 - 1] - tc[0] < 10.0:
            continue
        for k2 in range(k1 + 4, n - 4, stride):
            if tc[k2 - 1] - tc[k1] < 2.5:
                continue
            if tc[-1] - tc[k2] < 5.0:
                continue
            sse = (P.const_sse(0, k1) + P.const_sse(k1, k2)
                   + P.const_sse(k2, n))
            if best_spike is None or sse < best_spike[0]:
                best_spike = (sse, k1, k2,
                              P.const_mean(k1, k2),
                              P.const_mean(0, k1),
                              P.const_mean(k2, n))

    # ---- gates + penalised selection ----
    cands = []  # (score, label, sse, k, ...)
    if best_step is not None:
        sse, k, jump = best_step
        delta = (sse0 - sse) / (sigma * sigma)
        se_diff = sigma * math.sqrt(1.0 / k + 1.0 / (n - k))
        # the step must be established before the final tail: a tail-only
        # bump (rule C) inflates the post mean but leaves the post segment
        # before the last 5 readings at the old level
        jump_early = 0.0
        if n - k >= 12:
            jump_early = med(yc[k:n - 5]) - med(yc[:k])
        if (delta > 30.0 and jump > max(0.15, 4.0 * se_diff)
                and jump_early > max(0.12, 0.5 * jump)):
            cands.append((sse + pen * 3, "step_stable", sse, k))
    if best_rise is not None:
        sse, k, slope, total = best_rise
        delta = (sse0 - sse) / (sigma * sigma)
        # slope significance on binned medians (robust to correlated noise)
        bt = binned_slope_test(tc, yc, k)
        binned_ok = False
        if bt is not None:
            bslope, btstat, btotal, bend, bpre_end = bt
            if (bslope > 0 and btstat > 3.0 and btotal > 0.20
                    and bend > 0.15 and bpre_end > 0.12):
                binned_ok = True
        # the end level (median of the last 20%) must not be a return to
        # an earlier regime: a fitted line overshoots the end of a
        # low-to-high regime return, the end median does not
        end_lvl = med(yc[-max(5, n // 5):])
        regime_return = earlier_sustained_level(yc, tc, end_lvl, k)
        if (delta > 30.0 and total > 0.25 and binned_ok
                and not regime_return):
            cands.append((sse + pen * 4, "sustained_rise", sse, k))
    if best_spike is not None:
        sse, k1, k2, mid_lvl, pre_lvl, post_lvl = best_spike
        delta = (sse0 - sse) / (sigma * sigma)
        # elevation is judged by the peak (rolling median inside the
        # elevated segment), not the segment mean: a spike that decays
        # spends much of the segment below its peak
        roll = [med(yc[max(0, i - 2):min(n, i + 3)]) for i in range(n)]
        peak = max(roll[k1:k2]) if k2 > k1 else mid_lvl
        if (delta > 30.0 and peak - pre_lvl > 0.30
                and peak - post_lvl > 0.25
                and abs(post_lvl - pre_lvl) < 0.35
                and (k2 - k1) >= 4):
            cands.append((sse + pen * 5, "spike_recovery", sse, k1, k2))

    base_pre_all = P.const_mean(0, max(6, n // 4))

    def rule_c():
        """Rule C: a clear upward departure only at the very end, 2-5
        elevated active readings, last active time minus the midpoint
        between the last pre-departure active time and the first elevated
        tail active time < 7 days. Excludes a return to an earlier high
        regime and a decaying restart transient after a gap."""
        base = base_pre_all
        thr = base + max(0.22, 3.0 * sigma)
        last_below = None
        for i in range(n - 1, -1, -1):
            if yc[i] <= thr:
                last_below = i
                break
        if last_below is None:
            return False
        tail = yc[last_below + 1:]
        if not (2 <= len(tail) <= 5):
            return False
        if any(x <= thr for x in tail):
            return False
        tail_med = med(tail)
        if tail_med - base < max(0.28, 3.0 * sigma):
            return False
        pre_tail = yc[max(0, last_below - 9):last_below + 1]
        if pre_tail and med(pre_tail) > thr:
            return False
        # the departure must be a clear jump from the level just before
        # the tail, not a slow drift that merely ends above the early
        # baseline (a drifting no_change case must not trigger C)
        if pre_tail and tail_med - med(pre_tail) < max(0.25, 2.5 * sigma):
            return False
        # return to an earlier high regime does not trigger C
        if earlier_sustained_level(yc, tc, tail_med, last_below):
            return False
        # decaying restart transient after a gap does not trigger C
        gap_before = tc[last_below + 1] - tc[last_below]
        if gap_before > 2.5 and len(tail) >= 2 and tail[0] >= tail[-1] + 0.1:
            return False
        midpoint = 0.5 * (tc[last_below] + tc[last_below + 1])
        return (tc[-1] - midpoint) < 7.0

    def no_change_or_c():
        return ("insufficient_data", None) if rule_c() else ("no_change", None)

    if not cands:
        return no_change_or_c()
    cands.sort(key=lambda c: c[0])
    score, label = cands[0][0], cands[0][1]

    # A late flat step can masquerade as a slow rise (a small pre-step
    # drift plus the step). If the winner is a rise but a valid step split
    # sits later, the post-step level is flat, and the step fits nearly as
    # well as the rise, prefer the step.
    if label == "sustained_rise" and best_step is not None:
        sse_s, k_s, jump_s = best_step
        delta_s = (sse0 - sse_s) / (sigma * sigma)
        se_d = sigma * math.sqrt(1.0 / k_s + 1.0 / (n - k_s))
        if (delta_s > 30.0 and jump_s > max(0.15, 4.0 * se_d)
                and k_s > cands[0][3]):
            bt2 = binned_slope_test(tc, yc, k_s)
            flat = bt2 is not None and abs(bt2[1]) < 2.0 and bt2[4] < 0.12
            if flat and sse_s < 1.5 * cands[0][2]:
                label = "step_stable"
                cands[0] = (cands[0][0], "step_stable", sse_s, k_s)

    if label == "spike_recovery":
        _, _, _, k1, k2 = cands[0]
        sse, k1, k2, mid_lvl, pre_lvl, post_lvl = best_spike
        mid = 0.5 * (pre_lvl + mid_lvl)
        oi = walk_back(yc, tc, k1, mid)
        onset = 0.5 * (tc[oi - 1] + tc[oi]) if oi > 0 else tc[0]
        return "spike_recovery", onset

    if label == "step_stable":
        _, _, _, k = cands[0]
        pre_lvl = P.const_mean(0, k)
        post_lvl = P.const_mean(k, n)
        # a return to an earlier high regime is not a step
        if earlier_sustained_level(yc, tc, post_lvl, k):
            return no_change_or_c()
        mid = 0.5 * (pre_lvl + post_lvl)
        oi = walk_back(yc, tc, k, mid)
        # if the walk-back lands far before the fitted split (a mid-series
        # noise excursion pulled the split), trust the split instead
        if tc[k] - tc[oi] > 12.0:
            oi = k
        onset = 0.5 * (tc[oi - 1] + tc[oi]) if oi > 0 else tc[0]
        return "step_stable", onset

    # sustained_rise: onset from the intersection of the fitted post-onset
    # curve (on the clear region only) with the pre-change level.
    _, _, _, k = cands[0]
    pre_lvl = P.const_mean(0, k)
    onset = rise_onset(tc, yc, P, k, pre_lvl, sigma)
    return "sustained_rise", onset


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
