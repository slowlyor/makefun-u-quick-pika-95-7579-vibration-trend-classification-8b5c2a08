"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file from MAKEFUN_INPUT_DIR and writes one
JSON line per matching .out file to MAKEFUN_OUTPUT_DIR.  All analysis is
done in log space.  Python 3.13, standard library only, deterministic.
"""

import bisect
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

EPS = 1e-12
TINY = 1e-9


def median(vals):
    """Median with the mean of the two middle values for even counts."""
    xs = sorted(vals)
    n = len(xs)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return xs[mid]
    return (xs[mid - 1] + xs[mid]) / 2.0


# ---------------------------------------------------------------- floor stage
# Removes low inactive floor readings while never removing a genuine low
# baseline that precedes a step.  Works on the original values.

def _floor_detect(ts, vals):
    n = len(ts)
    active = [True] * n
    for _ in range(3):
        idx = [i for i in range(n) if active[i]]
        m = len(idx)
        if m < 8:
            break
        at = [ts[i] for i in idx]
        av = [vals[i] for i in idx]
        total_span = at[-1] - at[0]
        # Low run at the very start of the series.
        j = 0
        while j < m and av[j] <= 0.12:
            j += 1
        if j >= 3 and j + 5 <= m:
            run_max = max(av[:j])
            next_med = median(av[j:j + 5])
            run_span = at[j - 1] - at[0]
            if (next_med >= 2.5 * max(run_max, TINY)
                    and run_span < 0.30 * total_span):
                for i in idx[:j]:
                    active[i] = False
                continue
        # Sorted-value gaps.
        order = sorted(range(m), key=lambda k: av[k])
        sv = [av[k] for k in order]
        kept = []  # (lower value, upper value)
        for a in range(m - 1):
            lo_v, hi_v = sv[a], sv[a + 1]
            if lo_v > 0 and hi_v / lo_v >= 1.45:
                kept.append((lo_v, hi_v))
        if not kept:
            break
        accepted = False
        # Floor gaps first, highest floor boundary first.
        floor_cands = [c for c in kept if c[0] <= 0.25]
        floor_cands.sort(key=lambda c: -c[0])
        for boundary, _hi in floor_cands:
            lower_times = [at[k] for k in range(m) if av[k] <= boundary]
            upper_times = [at[k] for k in range(m) if av[k] > boundary]
            nl, nu = len(lower_times), len(upper_times)
            if nl < 3 or nu < 5:
                continue
            lo_t0, lo_t1 = lower_times[0], lower_times[-1]
            lower_span = lo_t1 - lo_t0
            upper_span = upper_times[-1] - upper_times[0]
            bracketed = (sum(1 for t in upper_times if t < lo_t0) >= 3
                         and sum(1 for t in upper_times if t > lo_t1) >= 3)
            at_start = (abs(lo_t0 - at[0]) <= TINY
                        and lower_span < 0.25 * total_span
                        and boundary <= 0.15)
            sparse = ((nl / max(lower_span, TINY))
                      < 0.25 * (nu / max(upper_span, TINY)))
            overlapping = sum(1 for t in upper_times
                              if lo_t0 < t < lo_t1) >= 3
            if bracketed or at_start or sparse or overlapping:
                for i in idx:
                    if vals[i] <= boundary:
                        active[i] = False
                accepted = True
                break
        if accepted:
            continue
        # Large-gap candidate over all kept pairs.
        boundary, _hi = max(kept, key=lambda c: c[1] / c[0])
        ratio = _hi / boundary if boundary > 0 else 0.0
        if ratio < 4.0:
            break
        lower_times = [at[k] for k in range(m) if av[k] <= boundary]
        upper_times = [at[k] for k in range(m) if av[k] > boundary]
        if len(lower_times) < 3 or len(upper_times) < 5:
            break
        lo_t0, lo_t1 = lower_times[0], lower_times[-1]
        up_t0, up_t1 = upper_times[0], upper_times[-1]
        lower_frac = (sum(1 for t in lower_times if up_t0 < t < up_t1)
                      / len(lower_times))
        upper_frac = (sum(1 for t in upper_times if lo_t0 < t < lo_t1)
                      / len(upper_times))
        lower_med = median([av[k] for k in range(m) if av[k] <= boundary])
        upper_med = median([av[k] for k in range(m) if av[k] > boundary])
        if (lower_frac >= 0.5 and upper_frac >= 0.3
                and lower_med < 0.3 * upper_med
                and boundary < 0.6 * upper_med):
            for i in idx:
                if vals[i] <= boundary:
                    active[i] = False
            continue
        break
    return [i for i in range(n) if active[i]]


# ------------------------------------------------------- noise and glitches

def _estimate_sigma(y):
    if len(y) < 3:
        return 0.02
    diffs = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    med = median(diffs)
    mad = median([abs(d - med) for d in diffs])
    return max(1.4826 * mad / math.sqrt(2.0), 0.02)


def _deglitch(y, sigma):
    """Replace isolated sensor glitches by the median of nearby readings."""
    n = len(y)
    dev = max(0.8, 8.0 * sigma)
    near = max(0.25, 2.5 * sigma)
    flagged = [False] * n
    meds = [0.0] * n
    for i in range(n):
        lo = max(0, i - 4)
        hi = min(n, i + 5)
        neigh = [y[k] for k in range(lo, hi) if k != i]
        if len(neigh) < 3:
            continue
        med = median(neigh)
        meds[i] = med
        if abs(y[i] - med) > dev:
            ok = False
            if i - 1 >= 0 and abs(y[i - 1] - med) <= near:
                ok = True
            if i + 1 < n and abs(y[i + 1] - med) <= near:
                ok = True
            if ok:
                flagged[i] = True
    out = list(y)
    for i in range(n):
        if flagged[i]:
            lo = max(0, i - 4)
            hi = min(n, i + 5)
            neigh = [y[k] for k in range(lo, hi) if k != i]
            if neigh:
                out[i] = median(neigh)
    return out


# ------------------------------------------------------------- prefix sums
# Times are centred by the first timestamp and values by the series median,
# so every slice fit below is O(1) from prefix sums.

class Prefix:
    def __init__(self, ts, ys):
        self.n = len(ts)
        self.t0 = ts[0] if ts else 0.0
        self.med = median(ys)
        n = self.n
        self.st = [0.0] * (n + 1)
        self.st2 = [0.0] * (n + 1)
        self.st3 = [0.0] * (n + 1)
        self.st4 = [0.0] * (n + 1)
        self.sv = [0.0] * (n + 1)
        self.stv = [0.0] * (n + 1)
        self.st2v = [0.0] * (n + 1)
        self.sv2 = [0.0] * (n + 1)
        for i in range(n):
            t = ts[i] - self.t0
            v = ys[i] - self.med
            t2 = t * t
            self.st[i + 1] = self.st[i] + t
            self.st2[i + 1] = self.st2[i] + t2
            self.st3[i + 1] = self.st3[i] + t2 * t
            self.st4[i + 1] = self.st4[i] + t2 * t2
            self.sv[i + 1] = self.sv[i] + v
            self.stv[i + 1] = self.stv[i] + t * v
            self.st2v[i + 1] = self.st2v[i] + t2 * v
            self.sv2[i + 1] = self.sv2[i] + v * v

    def _s(self, arr, i, j):
        return arr[j] - arr[i]

    def const(self, i, j):
        """(mean, sse) of a constant fit on slice [i, j)."""
        n = j - i
        if n <= 0:
            return 0.0, 0.0
        sv = self._s(self.sv, i, j)
        sv2 = self._s(self.sv2, i, j)
        mean = self.med + sv / n
        sse = max(sv2 - sv * sv / n, 0.0)
        return mean, sse

    def linear(self, i, j):
        """(slope, intercept, sse) of a least-squares line on [i, j)."""
        n = j - i
        mean, csse = self.const(i, j)
        if n < 2:
            return 0.0, 0.0, csse
        st = self._s(self.st, i, j)
        st2 = self._s(self.st2, i, j)
        sv = self._s(self.sv, i, j)
        stv = self._s(self.stv, i, j)
        sv2 = self._s(self.sv2, i, j)
        den = n * st2 - st * st
        if abs(den) < EPS:
            return 0.0, sv / n, csse
        slope = (n * stv - st * sv) / den
        inter = (sv - slope * st) / n
        sse = (sv2 - 2.0 * (inter * sv + slope * stv)
               + n * inter * inter + 2.0 * inter * slope * st
               + slope * slope * st2)
        return slope, inter, max(sse, 0.0)

    def quad(self, i, j):
        """Quadratic fit on [i, j): (curvature, linear, const, sse) or None.

        Solved in a slice-mean-centred, spread-scaled coordinate, then the
        coefficients are converted back to centred-time coordinates.
        """
        n = j - i
        if n < 6:
            return None
        st = self._s(self.st, i, j)
        st2 = self._s(self.st2, i, j)
        st3 = self._s(self.st3, i, j)
        st4 = self._s(self.st4, i, j)
        sv = self._s(self.sv, i, j)
        stv = self._s(self.stv, i, j)
        st2v = self._s(self.st2v, i, j)
        sv2 = self._s(self.sv2, i, j)
        tbar = st / n
        s2c = st2 - st * st / n
        if s2c <= EPS:
            return None
        spread = math.sqrt(s2c / n)
        if spread <= EPS:
            return None
        # Central moments of time about the slice mean.
        m3 = (st3 - 3.0 * tbar * st2 + 3.0 * tbar * tbar * st
              - n * tbar ** 3)
        m4 = (st4 - 4.0 * tbar * st3 + 6.0 * tbar * tbar * st2
              - 4.0 * tbar ** 3 * st + n * tbar ** 4)
        u3 = m3 / spread ** 3
        u4 = m4 / spread ** 4
        # Sums of v against powers of u = (t - tbar) / spread.
        svu = (stv - tbar * sv) / spread
        svu2 = (st2v - 2.0 * tbar * stv + tbar * tbar * sv) / (spread ** 2)
        # Normal equations in u: [[n,0,n],[0,n,u3],[n,u3,u4]] a = [sv,svu,svu2]
        mat = [[float(n), 0.0, float(n)],
               [0.0, float(n), u3],
               [float(n), u3, u4]]
        rhs = [sv, svu, svu2]
        sol = _solve3(mat, rhs)
        if sol is None:
            return None
        a0, a1, a2 = sol
        sse = (sv2 - 2.0 * (a0 * sv + a1 * svu + a2 * svu2)
               + a0 * a0 * n + 2.0 * a0 * a2 * n + a1 * a1 * n
               + 2.0 * a1 * a2 * u3 + a2 * a2 * u4)
        s2 = spread * spread
        curv = a2 / s2
        lin = a1 / spread - 2.0 * a2 * tbar / s2
        const = a0 - a1 * tbar / spread + a2 * tbar * tbar / s2
        return curv, lin, const, max(sse, 0.0)


def _solve3(mat, rhs):
    """Gaussian elimination with partial pivoting on a 3x3 system."""
    a = [row[:] + [rhs[k]] for k, row in enumerate(mat)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < EPS:
            return None
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
        for r in range(col + 1, 3):
            f = a[r][col] / a[col][col]
            for c in range(col, 4):
                a[r][c] -= f * a[col][c]
    x = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        s = a[r][3] - sum(a[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = s / a[r][r]
    return x


def _line_fit(xs, ys):
    """Least-squares line on two lists: (slope, intercept, rmse, se_slope)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my, 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    inter = my - slope * mx
    rmse = math.sqrt(sum((y - (inter + slope * x)) ** 2
                         for x, y in zip(xs, ys)) / n)
    se = rmse / math.sqrt(sxx)
    return slope, inter, rmse, se


def _binned_slope(ts, y, k):
    """Binned slope test on the post-split segment starting at k.

    Returns (slope, t, total_rise, end_rise, pre_end_rise) or None.
    """
    n = len(ts)
    m = n - k
    if m < 3:
        return None
    nb = 8 if m >= 32 else (5 if m >= 20 else 3)
    if m < nb:
        return None
    bs = m // nb
    bins = []
    start = k
    for b in range(nb):
        end = start + bs if b < nb - 1 else n
        if end > start:
            bins.append((start, end))
        start = end
    if len(bins) < 3:
        return None
    bt = [median(ts[a:b]) for a, b in bins]
    bv = [median(y[a:b]) for a, b in bins]
    slope, _inter, _rmse, se = _line_fit(bt, bv)
    tstat = slope / se if se != 0 else 0.0
    total = slope * (bt[-1] - bt[0])
    end_rise = bv[-1] - bv[0]
    pre_end = bv[-2] - bv[0] if len(bv) >= 3 else end_rise
    return slope, tstat, total, end_rise, pre_end


def _rolling_median(y):
    """Centred five-reading rolling median of a series."""
    n = len(y)
    out = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        out.append(median(y[lo:hi]))
    return out


def _walk_back(series, k, level):
    """First elevated index walking left from split k past `level`."""
    i = k
    while i > 0 and series[i - 1] > level:
        i -= 1
    return i


def _regime_return(ts, y, level, cutoff, tol=0.08):
    """True when `level` matches an earlier sustained ten-day window."""
    n = len(ts)
    eff = min(cutoff, n)
    if eff < 6:
        return False
    last_start = ts[eff - 1] - 10.0
    j = 0
    while True:
        start = ts[0] + 2.0 * j
        if start > last_start:
            break
        lo = bisect.bisect_left(ts, start, 0, eff)
        hi = bisect.bisect_right(ts, start + 10.0, 0, eff)
        if hi - lo >= 6:
            if abs(median(y[lo:hi]) - level) <= tol:
                return True
        j += 1
    return False


# ---------------------------------------------------------- candidate models

def _confirmed(ts, k, n):
    """Section 11: at least 6 readings before onset spanning 10 days, and
    at least 7 at/after onset spanning 14 days."""
    return (k >= 6 and n - k >= 7
            and ts[k - 1] - ts[0] >= 10.0
            and ts[-1] - ts[k] >= 14.0)


def _best_step(ps, ts, n):
    best = None  # (error, k, jump)
    for k in range(6, n - 6):
        if not _confirmed(ts, k, n):
            continue
        _m1, e1 = ps.const(0, k)
        _m2, e2 = ps.const(k, n)
        err = e1 + e2
        if best is None or err < best[0]:
            mean_pre, _ = ps.const(0, k)
            mean_post, _ = ps.const(k, n)
            best = (err, k, mean_post - mean_pre)
    return best


def _best_rise(ps, ts, n):
    best = None  # (error, k, total_rise)
    for k in range(6, n - 6):
        if not _confirmed(ts, k, n):
            continue
        slope, _i, lerr = ps.linear(k, n)
        if slope <= 0:
            continue
        _m, cerr = ps.const(0, k)
        err = cerr + lerr
        if best is None or err < best[0]:
            total = slope * (ts[-1] - ts[k])
            best = (err, k, total)
    return best


def _best_spike(ps, ts, n):
    stride = max(1, n // 150)
    best = None  # (error, k1, k2)
    k1 = 6
    while k1 < n - 12:
        if ts[k1 - 1] - ts[0] >= 10.0:
            k2 = k1 + 4
            while k2 < n - 4:
                if (ts[k2 - 1] - ts[k1] >= 2.5
                        and ts[-1] - ts[k2] >= 5.0):
                    _a, e1 = ps.const(0, k1)
                    _b, e2 = ps.const(k1, k2)
                    _c, e3 = ps.const(k2, n)
                    err = e1 + e2 + e3
                    if best is None or err < best[0]:
                        best = (err, k1, k2)
                k2 += stride
        k1 += stride
    return best


# ------------------------------------------------------------------- rule C

def _rule_c(ts, y, sigma, n):
    """Tail-only departure rule.  True when it fires (insufficient_data)."""
    m = max(6, n // 4)
    base = sum(y[:m]) / m
    thr = base + max(0.22, 3.0 * sigma)
    last_below = -1
    for i in range(n - 1, -1, -1):
        if y[i] <= thr:
            last_below = i
            break
    if last_below < 0:
        return False
    tail = y[last_below + 1:]
    if not (2 <= len(tail) <= 5):
        return False
    if any(v <= thr for v in tail):
        return False
    tail_med = median(tail)
    if tail_med - base < max(0.28, 3.0 * sigma):
        return False
    pre = y[max(0, last_below - 9):last_below + 1]
    pre_med = median(pre)
    if pre_med > thr:
        return False
    if tail_med - pre_med < max(0.25, 2.5 * sigma):
        return False
    if _regime_return(ts, y, tail_med, last_below):
        return False
    if (ts[last_below + 1] - ts[last_below] > 2.5 and len(tail) >= 2
            and tail[0] - tail[-1] >= 0.1):
        return False
    mid = (ts[last_below] + ts[last_below + 1]) / 2.0
    return ts[-1] - mid < 7.0


# ------------------------------------------------------- selection adjustments

def _adjust_step_rise(winner, step_cand, rise_cand, ps, ts, y, sigma, n,
                      penalty):
    """Section 16: rise-to-step, then step-to-rise near-tie adjustments.

    Candidates are dicts with keys: label, score, error, k.  Returns the
    winning candidate dict (or None).
    """
    if winner is not None and winner["label"] == "sustained_rise":
        raw_step = _best_step(ps, ts, n)
        if raw_step is not None:
            serr, sk, sjump = raw_step
            base_err = ps.const(0, n)[1]
            se = sigma * math.sqrt(1.0 / sk + 1.0 / (n - sk))
            if (base_err - serr) / (sigma * sigma) > 30.0 \
                    and sjump > max(0.15, 4.0 * se) \
                    and sk > winner["k"]:
                bt = _binned_slope(ts, y, sk)
                if bt is not None:
                    _s, tstat, _tr, _er, pre_end = bt
                    if abs(tstat) < 2.0 and pre_end < 0.12 \
                            and serr < 1.5 * winner["error"]:
                        return {"label": "step_stable",
                                "score": winner["score"],
                                "error": serr, "k": sk}
    if winner is not None and winner["label"] == "step_stable" \
            and step_cand is not None and rise_cand is not None:
        if step_cand["score"] - rise_cand["score"] < penalty:
            return rise_cand
    return winner


# ------------------------------------------------------------ rise onset, 1/3
# Walk-back estimator on the smoothed series, with the plateau check and
# the quadratic refinement for accelerating rises.

def _rise_walk_back(ts, y, k, sigma, baseline, ps_smooth):
    """Returns (onset, crossing_index, stop_index, no_crossing)."""
    n = len(ts)
    sm = _rolling_median(y)
    margin = max(0.02, 0.35 * sigma)
    thr = baseline + max(0.15, 2.5 * sigma)
    split_mid = (ts[k - 1] + ts[k]) / 2.0 if k > 0 else ts[0]
    crossing = None
    for i in range(6, n - 4):
        if sm[i] > thr and all(sm[j] > thr for j in range(i + 1, min(i + 5, n))):
            crossing = i
            break
    if crossing is None:
        return split_mid, None, None, True
    stop = crossing
    while stop > 3:
        prev3 = median(sm[stop - 3:stop])
        if prev3 <= baseline + margin:
            break
        stop -= 1
    if stop <= 3:
        return split_mid, crossing, stop, False
    onset = (ts[stop - 1] + ts[stop]) / 2.0
    # Plateau check: a quick jump followed by ~10 flat days is a regime
    # shift, not the rise; the rise proper starts where the climb begins.
    if sm[-1] - baseline > 0.5 and stop - 1 >= 0:
        jump = False
        j_end = min(n - 1, stop + 2)
        for j in range(max(0, stop - 2), j_end):
            if j + 1 >= n:
                break
            if ts[j + 1] - ts[j] <= 2.0 and sm[j + 1] - sm[j] > 0.12:
                idx6 = None
                for q in range(j + 1, n):
                    if ts[q] >= ts[stop - 1] + 6.0:
                        idx6 = q
                        break
                if idx6 is not None and sm[idx6] - sm[stop - 1] > 0.12:
                    jump = True
                break
        if jump:
            idx10 = None
            for q in range(n):
                if ts[q] >= ts[stop] + 10.0:
                    idx10 = q
                    break
            if idx10 is not None and sm[idx10] - sm[stop] < 0.1:
                plateau = median(sm[stop:min(stop + 5, n)])
                m = stop
                while m < n:
                    idxm = None
                    for q in range(m, n):
                        if ts[q] >= ts[m] + 10.0:
                            idxm = q
                            break
                    if idxm is not None and sm[idxm] - sm[m] > 0.1:
                        adv = m
                        while adv < n and sm[adv] <= plateau + 0.08:
                            adv += 1
                        if adv > 0:
                            onset = (ts[adv - 1] + ts[adv]) / 2.0
                        else:
                            onset = ts[0]
                        stop = adv
                        break
                    m += 1
    # Quadratic refinement, accelerating rises only.
    if stop > 3:
        fit = ps_smooth.quad(k, n)
        if fit is not None:
            curv, lin, const, _sse = fit
            span = ts[-1] - ts[k]
            if curv > 0 and abs(curv) * span * span > 0.1:
                target = baseline - ps_smooth.med
                disc = lin * lin - 4.0 * curv * (const - target)
                if disc >= 0:
                    root = math.sqrt(disc)
                    t0 = ps_smooth.t0
                    roots = [(-lin + root) / (2.0 * curv) + t0,
                             (-lin - root) / (2.0 * curv) + t0]
                    keep = [r for r in roots
                            if onset - 15.0 <= r <= onset + 5.0]
                    if keep:
                        onset = max(keep)
                        onset = min(max(onset, ts[0]), ts[crossing])
    return onset, crossing, stop, False


# ------------------------------------------------------------ rise onset, 2/3
# Broken-line kink search: flat before the kink, rising after it.

def _broken_line(ps, ts, n, kink_idx, want_quad):
    """Fit c + b*u + q*u^2 (u = max(0, t - kink)) over all readings.

    Returns (sse, slope, curvature) or None.  `want_quad` False fits the
    linear version (no curvature term).
    """
    kt = ts[kink_idx]
    # Sums over the post-kink segment of u powers and u*v products,
    # expanded from the prefix sums by the binomial theorem.
    # u = t - kt (t in centred coords, so shift by kt - t0).
    kc = kt - ps.t0
    # Segment sums for indices >= kink_idx.
    st = ps.st[n] - ps.st[kink_idx]
    st2 = ps.st2[n] - ps.st2[kink_idx]
    st3 = ps.st3[n] - ps.st3[kink_idx]
    st4 = ps.st4[n] - ps.st4[kink_idx]
    sv = ps.sv[n] - ps.sv[kink_idx]
    stv = ps.stv[n] - ps.stv[kink_idx]
    st2v = ps.st2v[n] - ps.st2v[kink_idx]
    sv2_all = ps.sv2[n]
    m_post = n - kink_idx
    # Sums of u^k over the post segment.
    u1 = st - m_post * kc
    u2 = st2 - 2.0 * kc * st + m_post * kc * kc
    u3 = st3 - 3.0 * kc * st2 + 3.0 * kc * kc * st - m_post * kc ** 3
    u4 = (st4 - 4.0 * kc * st3 + 6.0 * kc * kc * st2
          - 4.0 * kc ** 3 * st + m_post * kc ** 4)
    uv = stv - kc * sv
    u2v = st2v - 2.0 * kc * stv + kc * kc * sv
    sv_all = ps.sv[n]
    if want_quad:
        mat = [[float(n), u1, u2],
               [u1, u2, u3],
               [u2, u3, u4]]
        rhs = [sv_all, uv, u2v]
        sol = _solve3(mat, rhs)
        if sol is None:
            return None
        c, b, q = sol
        sse = (sv2_all - 2.0 * (c * sv_all + b * uv + q * u2v)
               + c * c * n + 2.0 * c * b * u1 + (2.0 * c * q + b * b) * u2
               + 2.0 * b * q * u3 + q * q * u4)
        return max(sse, 0.0), b, q
    # Linear version: 2x2 system [[n, u1], [u1, u2]].
    det = n * u2 - u1 * u1
    if abs(det) < EPS:
        return None
    c = (sv_all * u2 - uv * u1) / det
    b = (n * uv - u1 * sv_all) / det
    sse = (sv2_all - 2.0 * (c * sv_all + b * uv)
           + c * c * n + 2.0 * c * b * u1 + b * b * u2)
    return max(sse, 0.0), b, 0.0


def _curve_dip(b, q, u_end):
    """How far the fitted curve c + b*u + q*u^2 falls below its starting
    level over the post-kink range [0, u_end]."""
    dip = 0.0
    if q > 0 and b < 0:
        u_star = -b / (2.0 * q)
        if u_star <= u_end:
            dip = b * b / (4.0 * q)
        else:
            dip = max(0.0, -(b * u_end + q * u_end * u_end))
    else:
        dip = max(0.0, -(b * u_end + q * u_end * u_end))
    return dip


def _kink_score(ps, ts, n, k):
    """Gated score for one kink candidate index: (score, slope, curv)."""
    quad = _broken_line(ps, ts, n, k, True)
    if quad is None:
        return None
    qerr, b, q = quad
    u_end = ts[-1] - ts[k]
    end_slope = b + 2.0 * q * u_end
    min_deriv = min(b, end_slope)
    if min_deriv < -0.001:
        lin = _broken_line(ps, ts, n, k, False)
        if lin is None:
            return None
        lerr, lb, _lq = lin
        if lb < 0.006:
            return None
        return lerr, lb, 0.0
    if b + 2.0 * q * 7.0 < 0.006 and b + q * 14.0 < 0.006:
        return None
    if b < 0 and q <= 0:
        return None
    return qerr, b, q


def _kink_search(ps, ts, y, n, sigma):
    """Returns (kink_time, slope, curvature) or None.

    After the usual best-score search and local refinement, a tie-break
    resolves near-ties in favour of the earliest departure: among the
    candidates within one stride of the best, any whose fit is within
    0.1*sigma^2 of the best score -- a fortieth of the
    indistinguishability scale the combination step already uses -- is
    tied with it, and the earliest tied candidate is the kink.  A
    candidate rejected only by the initial-slope gate still counts when
    its quadratic fit is admissible (it dips below its starting level
    by less than one noise sigma and is rising at the end), because
    that gate measures the fitted curve's early derivative, which a
    quadratic fit systematically underestimates for a two-stage rise.
    """
    if n < 20:
        return None
    stride = max(1, n // 200)
    cands = []
    k = 6
    while k < n - 6:
        cands.append(k)
        k += stride
    if n - 7 not in cands and n - 7 >= 6:
        cands.append(n - 7)
    best = None  # (score, k, slope, curv)
    for k in cands:
        if not _confirmed(ts, k, n):
            continue
        sc = _kink_score(ps, ts, n, k)
        if sc is None:
            continue
        if best is None or sc[0] < best[0]:
            best = (sc[0], k, sc[1], sc[2])
    if best is None:
        return None
    _bs, bk, _bb, _bq = best
    lo = max(6, bk - stride)
    hi = min(n - 6, bk + stride)
    for k in range(lo, hi + 1):
        if not _confirmed(ts, k, n):
            continue
        sc = _kink_score(ps, ts, n, k)
        if sc is None:
            continue
        if sc[0] < best[0]:
            best = (sc[0], k, sc[1], sc[2])
    best_score, best_k, best_b, best_q = best
    tie_margin = 0.1 * sigma * sigma
    first_k = best_k
    for k in range(max(6, best_k - stride), best_k):
        if not _confirmed(ts, k, n):
            continue
        sc = _kink_score(ps, ts, n, k)
        if sc is not None:
            val = sc[0]
        else:
            quad = _broken_line(ps, ts, n, k, True)
            if quad is None:
                continue
            qerr, b, q = quad
            u_end = ts[-1] - ts[k]
            if _curve_dip(b, q, u_end) > sigma:
                continue
            if b + 2.0 * q * u_end < 0:
                continue
            val = qerr
        if abs(val - best_score) <= tie_margin:
            first_k = k
            break
    return ts[first_k], best_b, best_q


def _ungated_broken_error(ps, ts, n, k):
    """SSE of the broken line at kink index k, without the slope gates."""
    quad = _broken_line(ps, ts, n, k, True)
    if quad is None:
        return None
    qerr, b, q = quad
    u_end = ts[-1] - ts[k]
    if min(b, b + 2.0 * q * u_end) < -0.001:
        lin = _broken_line(ps, ts, n, k, False)
        if lin is None:
            return None
        return lin[0]
    return qerr


# ------------------------------------------------------------ rise onset, 3/3

def _nearest_index(ts, t):
    j = bisect.bisect_left(ts, t)
    if j <= 0:
        return 0
    if j >= len(ts):
        return len(ts) - 1
    return j if ts[j] - t < t - ts[j - 1] else j - 1


def _combine_rise(ts, y, sigma, walk_onset, no_crossing, kink, baseline):
    """Combine the walk-back and kink estimators (section 21)."""
    if kink is None:
        return walk_onset
    ktime, kslope, kcurv = kink
    if no_crossing:
        return ktime
    if abs(ktime - walk_onset) <= 4.0:
        return max(ktime, walk_onset)
    n = len(ts)
    sm = _rolling_median(y)
    ki = _nearest_index(ts, ktime)
    wi = _nearest_index(ts, walk_onset)
    # The kink is unidentified when the two positions are statistically
    # indistinguishable on a likelihood-ratio scale.
    unidentified = False
    # Errors need the prefix structure of the cleaned series; it is passed
    # in through the module-level cache set by classify().
    ps = _LAST_PS[0]
    if ps is not None:
        ew = _ungated_broken_error(ps, ts, n, wi)
        ek = _ungated_broken_error(ps, ts, n, ki)
        if ew is not None and ek is not None:
            unidentified = (ew - ek) < 4.0 * sigma * sigma
    if ktime > walk_onset:
        return walk_onset if unidentified else ktime
    # Kink earlier than the walk-back: three checks in order.
    pre = [sm[i] for i in range(n)
           if ktime - 10.0 <= ts[i] < ktime]
    if len(pre) >= 4 and sum(1 for v in pre if v > baseline + 0.05) >= 2:
        return walk_onset
    if unidentified:
        return walk_onset
    window = walk_onset - ktime
    predicted = kslope * window + kcurv * window * window
    actual = sm[wi] - sm[ki]
    if predicted - actual > max(0.12, 2.5 * sigma):
        return walk_onset
    return ktime


_LAST_PS = [None]


# ----------------------------------------------------------------- classify

def _classify(ts, vals):
    """Classify one series.  Returns (label, onset_time or None)."""
    try:
        active = _floor_detect(ts, vals)
    except Exception:
        return "no_change", None
    if not active:
        return "insufficient_data", None
    ats = [ts[i] for i in active]
    avals = [vals[i] for i in active]
    n = len(ats)
    if n < 15:
        return "insufficient_data", None
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None
    try:
        y = [math.log(v) for v in avals]
        sigma = _estimate_sigma(y)
        cleaned = _deglitch(y, sigma)
        ps = Prefix(ats, cleaned)
        _LAST_PS[0] = ps
        sm = _rolling_median(cleaned)
        base_err = ps.const(0, n)[1]
        penalty = sigma * sigma * 10.0

        raw_step = _best_step(ps, ats, n)
        raw_rise = _best_rise(ps, ats, n)
        raw_spike = _best_spike(ps, ats, n)

        step_cand = None
        if raw_step is not None:
            serr, sk, sjump = raw_step
            se = sigma * math.sqrt(1.0 / sk + 1.0 / (n - sk))
            early_ok = False
            if n - sk >= 12:
                early = (median(cleaned[sk:n - 5])
                         - median(cleaned[:sk]))
                early_ok = early > max(0.12, 0.5 * sjump)
            if ((base_err - serr) / (sigma * sigma) > 30.0
                    and sjump > max(0.15, 4.0 * se)
                    and early_ok):
                step_cand = {"label": "step_stable",
                             "score": serr + 3.0 * penalty,
                             "error": serr, "k": sk}
        rise_cand = None
        if raw_rise is not None:
            rerr, rk, rtotal = raw_rise
            bt = _binned_slope(ats, cleaned, rk)
            end_n = max(5, n // 5)
            end_level = median(cleaned[n - end_n:])
            if ((base_err - rerr) / (sigma * sigma) > 30.0
                    and rtotal > 0.25
                    and bt is not None
                    and bt[0] > 0 and bt[1] > 3.0 and bt[2] > 0.20
                    and bt[3] > 0.15 and bt[4] > 0.12
                    and not _regime_return(ats, cleaned, end_level, rk)):
                rise_cand = {"label": "sustained_rise",
                             "score": rerr + 4.0 * penalty,
                             "error": rerr, "k": rk}
        spike_cand = None
        if raw_spike is not None:
            sperr, k1, k2 = raw_spike
            pre_level, _ = ps.const(0, k1)
            _mid, _ = ps.const(k1, k2)
            post_level, _ = ps.const(k2, n)
            peak = max(sm[k1:k2]) if k2 > k1 else pre_level
            if ((base_err - sperr) / (sigma * sigma) > 30.0
                    and peak - pre_level > 0.30
                    and peak - post_level > 0.25
                    and abs(post_level - pre_level) < 0.35
                    and k2 - k1 >= 4):
                spike_cand = {"label": "spike_recovery",
                              "score": sperr + 5.0 * penalty,
                              "error": sperr, "k": k1, "k2": k2}

        cands = [c for c in (step_cand, rise_cand, spike_cand)
                 if c is not None]
        if not cands:
            if _rule_c(ats, cleaned, sigma, n):
                return "insufficient_data", None
            return "no_change", None
        winner = cands[0]
        for c in cands[1:]:
            if c["score"] < winner["score"]:
                winner = c
        winner = _adjust_step_rise(winner, step_cand, rise_cand,
                                   ps, ats, cleaned, sigma, n, penalty)
        if winner is None:
            if _rule_c(ats, cleaned, sigma, n):
                return "insufficient_data", None
            return "no_change", None

        label = winner["label"]
        if label == "spike_recovery":
            _e, k1, k2 = raw_spike
            pre_level, _ = ps.const(0, k1)
            mid_level, _ = ps.const(k1, k2)
            walk = _walk_back(cleaned, k1, (pre_level + mid_level) / 2.0)
            onset = ((ats[walk - 1] + ats[walk]) / 2.0
                     if walk > 0 else ats[0])
            return label, onset
        if label == "step_stable":
            k = winner["k"]
            pre_level, _ = ps.const(0, k)
            post_level, _ = ps.const(k, n)
            if _regime_return(ats, cleaned, post_level, k):
                if _rule_c(ats, cleaned, sigma, n):
                    return "insufficient_data", None
                return "no_change", None
            walk = _walk_back(cleaned, k, (pre_level + post_level) / 2.0)
            if ats[k] - ats[walk] > 12.0:
                walk = k
            onset = ((ats[walk - 1] + ats[walk]) / 2.0
                     if walk > 0 else ats[0])
            return label, onset
        # sustained_rise
        k = winner["k"]
        baseline = median(cleaned[:k])
        ps_smooth = Prefix(ats, sm)
        walk_onset, crossing, stop, no_cross = _rise_walk_back(
            ats, cleaned, k, sigma, baseline, ps_smooth)
        kink = _kink_search(ps, ats, cleaned, n, sigma)
        onset = _combine_rise(ats, cleaned, sigma, walk_onset,
                              no_cross, kink, baseline)
        return label, onset
    except Exception:
        return "no_change", None


# --------------------------------------------------------------------- main

def _validate_case(obj):
    """Return (timestamps, values) or None when the case is invalid."""
    if not isinstance(obj, dict):
        return None
    ts = obj.get("timestamps")
    vs = obj.get("values")
    if not isinstance(ts, list) or not isinstance(vs, list):
        return None
    if len(ts) != len(vs) or len(ts) < 4:
        return None
    try:
        t = [float(x) for x in ts]
        v = [float(x) for x in vs]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(x) for x in t):
        return None
    if not all(math.isfinite(x) and x > 0 for x in v):
        return None
    return t, v


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        label, onset = "insufficient_data", None
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                line = fh.readline()
            obj = json.loads(line)
        except Exception:
            obj = {}
        case = _validate_case(obj)
        if case is not None:
            t, v = case
            label, onset = _classify(t, v)
            if onset is not None:
                onset = round(onset, 4)
                onset = min(max(onset, t[0]), t[-1])
        payload = json.dumps({"label": label, "onset_time": onset},
                             separators=(",", ":")) + "\n"
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(payload)


if __name__ == "__main__":
    main()
