#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Standard library only, deterministic, no network.

Method in brief
---------------
* Inactive ("floor") readings are a tight cluster far below the active
  baseline.  They are cut by scanning the sorted log-values from the
  bottom for the first large gap whose lower side is far below the
  upper side's median.  Floor readings never count as active.
* Isolated sensor glitches (one reading far from its time neighbours)
  are marked and excluded from level estimates, but they still count
  as active readings for the insufficient-data rules.
* Levels are tracked with equal-count time windows whose level is the
  85th percentile of log-values.  A high quantile is used because daily
  / weekly cycles make plain medians phase-biased when sampling is
  uneven, while a multiplicative change moves every quantile together.
* Classification compares early / late / peak window levels, then a
  two-line breakpoint fit locates the onset; step vs. rise is decided
  by whether the post-onset level keeps climbing at the end.
* Rules A / B / C from the brief are applied explicitly.
"""

import json
import math
import os
import sys
from bisect import bisect_left

# ---------------------------------------------------------------- helpers

LOG_GAP_FLOOR = 0.7      # ln gap that separates a floor cluster
FLOOR_RATIO = 0.2        # median(lower) / median(upper) must be below this
GLITCH_DEV = 1.2         # ln deviation from time neighbours => glitch
CHANGE_MIN = 0.14        # ln early->late move that counts as a change
SPIKE_PEAK = 0.45        # ln peak->early move needed for a spike
SPIKE_RECOVER = 0.30     # ln peak->late drop needed for a spike
SPIKE_LATE_MAX = 0.50    # ln late->early move still compatible with a spike
RISE_END_SLOPE = 0.10    # ln rise across the last post-onset quarter
ONSET_TOL_DAYS = 4.0


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return xs[m]
    return 0.5 * (xs[m - 1] + xs[m])


def quantile(xs, q):
    """Linear-interpolated q-quantile of a list of numbers."""
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    if n == 1:
        return xs[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def fit_line(xs, ys):
    """Least-squares y ~ a + b*x.  Returns (a, b, sse)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        return ys[0], 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return my, 0.0, sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    sse = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return a, b, sse


# ------------------------------------------------------- floor / glitches

def detect_floor(logv):
    """Return a boolean mask: True where the reading is an inactive
    floor reading.  Scans sorted log-values from the bottom for the
    first large gap whose lower side sits far below the upper side."""
    n = len(logv)
    if n < 4:
        return [False] * n
    order = sorted(range(n), key=lambda i: logv[i])
    sv = [logv[i] for i in order]
    floor = [False] * n
    for k in range(n - 1):
        gap = sv[k + 1] - sv[k]
        if gap <= LOG_GAP_FLOOR:
            continue
        lower = sv[:k + 1]
        upper = sv[k + 1:]
        if len(lower) < 1 or len(upper) < 3:
            continue
        if median(lower) < math.log(FLOOR_RATIO) + median(upper):
            for i in order[:k + 1]:
                floor[i] = True
            return floor
    return floor


def mark_glitches(ts, logv, active):
    """Mark isolated readings that deviate strongly from BOTH immediate
    time neighbours.  A cycle peak/trough is not a glitch: its
    neighbours sit mid-cycle, within ~0.5 log.  A lone glitch is far
    from both neighbours at once.  Glitches are only excluded from
    level estimates, never from active counts."""
    idx = [i for i in range(len(ts)) if active[i]]
    glitch = [False] * len(ts)
    m = len(idx)
    for p in range(1, m - 1):
        i = idx[p]
        d_prev = abs(logv[i] - logv[idx[p - 1]])
        d_next = abs(logv[i] - logv[idx[p + 1]])
        if d_prev <= GLITCH_DEV or d_next <= GLITCH_DEV:
            continue
        # The reading must also stand far from the local level itself:
        # a cycle trough stands far from its peak neighbours, but near
        # the local median, while a true glitch stands far from both.
        lo = max(0, p - 5)
        hi = min(m, p + 6)
        neigh = [logv[idx[q]] for q in range(lo, hi) if q != p]
        if len(neigh) < 6:
            continue
        if abs(logv[i] - median(neigh)) > GLITCH_DEV:
            glitch[i] = True
    return glitch


def mark_transients(ts, logv, active):
    """Mark restart transients: the first few active readings after a
    restart (series start, or after floor readings / a >5 day gap with
    no active reading) that sit well above the level the series settles
    at afterwards and decay toward it.  Transients are excluded from
    level estimates only, never from active counts."""
    idx = [i for i in range(len(ts)) if active[i]]
    trans = [False] * len(ts)
    m = len(idx)
    if m < 12:
        return trans
    starts = [0]
    for p in range(1, m):
        prev = idx[p - 1]
        gap = ts[idx[p]] - ts[prev]
        # a floor reading between them means a restart too
        floor_between = any(not active[j] and ts[prev] < ts[j] < ts[idx[p]]
                            for j in range(prev + 1, idx[p]))
        if gap > 5.0 or floor_between:
            starts.append(p)
    for s in starts:
        if s + 19 >= m:
            continue
        # settle level from readings well after the restart, using a
        # high quantile so a daily cycle cannot drag it to a trough
        settle = quantile([logv[idx[q]] for q in range(s + 10, s + 20)],
                          0.85)
        for p in range(s, min(s + 8, m)):
            i = idx[p]
            if logv[i] - settle <= 0.15:
                continue
            # the elevation must be temporary: a few readings later
            # the series must be back near the settled level
            later = median([logv[idx[q]] for q in range(p + 3, p + 9)])
            if abs(later - settle) > 0.15:
                continue
            trans[i] = True
            # keep marking a decaying tail while it stays above the
            # settled level and keeps falling
            q = p + 1
            prev_v = logv[i]
            while q < min(s + 12, m) and logv[idx[q]] > settle + 0.10 \
                    and logv[idx[q]] < prev_v:
                trans[idx[q]] = True
                prev_v = logv[idx[q]]
                q += 1
    return trans

# ---------------------------------------------------------- window levels

def window_levels(ts, logv, keep, q=0.85):
    """Split the kept readings into equal-count time windows and return
    a list of (center_time, level, t_start, t_end, count).  Level is a
    high quantile of log-values when a cycle is present (it tracks the
    top of the cycle and is insensitive to sampling phase) and the
    median otherwise (robust to restart transients)."""
    idx = [i for i in range(len(ts)) if keep[i]]
    n = len(idx)
    if n == 0:
        return []
    k = max(4, min(12, n // 8))
    k = min(k, n)
    wins = []
    base = n // k
    extra = n % k
    pos = 0
    for w in range(k):
        cnt = base + (1 if w < extra else 0)
        if cnt == 0:
            continue
        chunk = idx[pos:pos + cnt]
        pos += cnt
        vals = [logv[i] for i in chunk]
        wins.append((0.5 * (ts[chunk[0]] + ts[chunk[-1]]),
                     quantile(vals, q),
                     ts[chunk[0]], ts[chunk[-1]], len(chunk)))
    return wins


def breakpoint_fit(wins):
    """Two-line (independent) breakpoint fit over window levels.
    Returns (split_index, tau_time, sse) or None.  split_index is the
    first window of the post segment."""
    m = len(wins)
    if m < 5:
        return None
    xs = [w[0] for w in wins]
    ys = [w[1] for w in wins]
    best = None
    for s in range(2, m - 2):
        _, _, sse1 = fit_line(xs[:s], ys[:s])
        _, _, sse2 = fit_line(xs[s:], ys[s:])
        tot = sse1 + sse2
        if best is None or tot < best[2]:
            best = (s, 0.5 * (xs[s - 1] + xs[s]), tot)
    return best


def smooth_levels(ts, logv, keep, q=0.5):
    """Smoothed log level S(t) at each kept reading: the q-quantile of
    the kept readings within +/-3.5 days (widened to +/-7 if too few).
    q is the median normally, or the 85th percentile when a cycle is
    present: the median of a sparse 7-day window is phase-biased by
    the cycle, while the cycle top is stable.  Returns (times, values)
    in time order."""
    idx = [i for i in range(len(ts)) if keep[i]]
    out_t, out_s = [], []
    for p, i in enumerate(idx):
        for half in (3.5, 7.0):
            lo = bisect_left(ts, ts[i] - half, 0, len(ts))
            hi = bisect_left(ts, ts[i] + half + 1e-9, 0, len(ts))
            vals = [logv[j] for j in range(lo, hi) if keep[j]]
            if len(vals) >= 3:
                break
        if len(vals) >= 1:
            out_t.append(ts[i])
            out_s.append(quantile(vals, q))
    return out_t, out_s


def local_level(ts, logv, keep, t0, t1, q=0.85):
    """Quantile level of kept readings with t0 <= t < t1 (None if none)."""
    vals = [logv[i] for i in range(len(ts))
            if keep[i] and t0 <= ts[i] < t1]
    if not vals:
        return None
    return quantile(vals, q)


def post_end_rise(st, sv, tau, t_end):
    """Log rise across the post-onset segment on the smoothed curve:
    median S over its last fifth minus median S over its first fifth.
    Positive means the baseline is still climbing.  The fifths are
    far apart, so the comparison is not washed out by the smoothing
    window the way adjacent quarters are.  Returns None when either
    fifth has too few readings to judge."""
    span = t_end - tau
    if span <= 0:
        return None
    # the first fifth starts 7 days after the change so the centred
    # smoothing window has cleared it: otherwise the change itself
    # drags the first fifth down and a step looks like a rise
    first = [v for t, v in zip(st, sv)
             if tau + 7.0 <= t < tau + 7.0 + 0.2 * span]
    last = [v for t, v in zip(st, sv) if t >= t_end - 0.2 * span]
    if len(first) < 2 or len(last) < 2:
        return None
    return median(last) - median(first)


def cycle_present(ts, logv, active):
    """True when a daily / weekly cycle is present, judged by how much
    neighbouring active readings move: a cycle makes close readings
    differ by far more than noise (the 75th percentile of the jumps
    catches the peak-to-trough moves even when half the pairs are
    small), a step or a rise does not (only the one pair straddling a
    step is large).  Runs on active readings, before glitch flagging
    can remove cycle troughs."""
    idx = [i for i in range(len(ts)) if active[i]]
    if len(idx) < 10:
        return False
    d1, d2 = [], []
    for p in range(len(idx) - 1):
        g = ts[idx[p + 1]] - ts[idx[p]]
        dl = abs(logv[idx[p + 1]] - logv[idx[p]])
        if g <= 1.5:
            d1.append(dl)
        elif 2.5 <= g <= 4.5:
            d2.append(dl)
    if len(d1) >= 5 and quantile(d1, 0.75) > 0.35:
        return True
    if len(d2) >= 5 and quantile(d2, 0.75) > 0.50:
        return True
    return False


def rise_onset_record_raw(ts, logv, keep, tau, q):
    """Onset of a gradual rise from raw readings: the first reading
    that exceeds the pre-segment's 90th percentile by 5% and stays
    there (the next few readings' high quantile also above it).  Raw
    readings respond immediately, while the smoothed level lags by
    its window width; the high-quantile confirmation keeps a daily
    cycle from vetoing the crossing.  Falls back to tau."""
    pre_vals = [logv[i] for i in range(len(ts))
                if keep[i] and ts[i] < tau - 5.0]
    if len(pre_vals) < 4:
        pre_vals = [logv[i] for i in range(len(ts))
                    if keep[i] and ts[i] < tau]
    if not pre_vals:
        return tau
    thr = quantile(pre_vals, 0.90) + math.log(1.05)
    idx = [i for i in range(len(ts)) if keep[i]]
    for p, i in enumerate(idx):
        if logv[i] <= thr:
            continue
        nxt = [logv[j] for j in idx[p:p + 4]]
        if len(nxt) >= 2 and quantile(nxt, 0.85 if q > 0.5 else 0.5) > thr:
            prev_i = idx[p - 1] if p > 0 else None
            if prev_i is None:
                return ts[i]
            return 0.5 * (ts[prev_i] + ts[i])
    return tau


def rise_onset_record(st, sv, tau, t_start):
    """Onset of a gradual rise: the first time the smoothed level
    exceeds the pre-segment's maximum by 5% and stays above it.  A
    rise starts by making a new record high; the pre-segment's own
    oscillation never does, so the crossing marks where the rise
    begins rather than where it is steepest.  Falls back to tau."""
    pre_vals = [v for t, v in zip(st, sv) if t < tau - 5.0]
    if len(pre_vals) < 4:
        pre_vals = [v for t, v in zip(st, sv) if t < tau]
    if not pre_vals:
        return tau
    # the 90th percentile, not the maximum: a single phase-noise peak
    # in the pre segment would otherwise set the bar too high and
    # push the crossing late
    thr = quantile(pre_vals, 0.90) + math.log(1.05)
    for p, (t, v) in enumerate(zip(st, sv)):
        if v <= thr:
            continue
        nxt = sv[p:p + 4]
        if len(nxt) >= 2 and median(nxt) > thr:
            prev_t = st[p - 1] if p > 0 else t_start
            return 0.5 * (prev_t + t)
    return tau


def refine_rise_onset(ts, logv, keep, tau, t_start, t_end):
    """Finer breakpoint search on raw readings around tau.  The pre
    segment is a flat level (the baseline before the rise) and the post
    segment a line: forcing the pre segment flat stops the fit from
    absorbing the early rise into a sloping pre segment and pushing
    the breakpoint late.  Returns the refined onset time."""
    idx = [i for i in range(len(ts))
           if keep[i] and t_start <= ts[i] <= t_end]
    if len(idx) < 8:
        return tau
    xs = [ts[i] for i in idx]
    ys = [logv[i] for i in idx]
    best = None
    for k in range(4, len(idx) - 3):
        pre_med = median(ys[:k])
        sse1 = sum((y - pre_med) ** 2 for y in ys[:k])
        _, _, sse2 = fit_line(xs[k:], ys[k:])
        tot = sse1 + sse2
        if best is None or tot < best[1]:
            best = (0.5 * (xs[k - 1] + xs[k]), tot)
    return best[0] if best else tau


def step_onset_s(st, sv, pre_level, post_level, tau):
    """Onset of an abrupt step from the smoothed level: the crossing
    of the geometric mid-level between pre and post levels, taking
    the crossing nearest the coarse breakpoint.  The smoothed level
    (a high quantile when a cycle is present) is used because raw
    readings swing with the cycle: cycle troughs just after a step
    sit below mid-level and would push a raw-reading crossing late.
    Returns the midpoint between the last below-mid and first
    above-mid smoothed value, or tau if none is found."""
    mid = 0.5 * (pre_level + post_level)
    best = None
    for p, (t, v) in enumerate(zip(st, sv)):
        if v <= mid:
            continue
        nxt = sv[p:p + 4]
        if len(nxt) >= 2 and median(nxt) > mid:
            prev_t = st[p - 1] if p > 0 else t
            cand = 0.5 * (prev_t + t)
            if best is None or abs(cand - tau) < abs(best - tau):
                best = cand
    return best if best is not None else tau


def step_onset(ts, logv, keep, pre_level, post_level, tau, t_start, t_end):
    """Onset of an abrupt step: the sustained crossing of the
    geometric mid-level between pre and post levels, searched over the
    whole series (the coarse breakpoint can be well off, so the search
    is not tied to it) and taking the crossing nearest the breakpoint.
    Sustained means the next few readings stay above mid-level, so a
    cycle peak or a lone noise spike does not trigger it.  Returns the
    midpoint between the last below-mid and first above-mid reading,
    or tau if none is found."""
    mid = 0.5 * (pre_level + post_level)
    idx = [i for i in range(len(ts))
           if keep[i] and t_start <= ts[i] <= t_end]
    best = None
    for p, i in enumerate(idx):
        if logv[i] <= mid:
            continue
        nxt = [logv[j] for j in idx[p:p + 5]]
        if len(nxt) >= 3 and quantile(nxt, 0.85) > mid:
            prev_i = idx[p - 1] if p > 0 else None
            cand = ts[i] if prev_i is None else 0.5 * (ts[prev_i] + ts[i])
            if best is None or abs(cand - tau) < abs(best - tau):
                best = cand
    return best if best is not None else tau


# ------------------------------------------------------- spike / rule C

def find_spike(ts, logv, keep, early):
    """Find a spike: a cluster of >= 3 readings above early + 0.35 log,
    chained with gaps of at most 3 days and spanning at least 2 days,
    followed by a recovery (readings after the cluster back near the
    early level).  Returns the onset time of the first such cluster,
    or None.  A departure that runs to the end of the series has no
    recovery and is not a spike (rule C territory)."""
    idx = [i for i in range(len(ts)) if keep[i]]
    thr = early + 0.35
    if len(idx) < 6:
        return None
    # cluster the above-threshold readings
    above = [i for i in idx if logv[i] > thr]
    if len(above) < 3:
        return None
    clusters = [[above[0]]]
    for i in above[1:]:
        if ts[i] - ts[clusters[-1][-1]] <= 3.0:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    for cl in clusters:
        if len(cl) < 3:
            continue
        if ts[cl[-1]] - ts[cl[0]] < 2.0:
            continue
        if max(logv[i] for i in cl) <= early + 0.45:
            continue
        # need readings before the cluster (a confirmed change needs
        # a pre-onset group) and a recovery after it: the first few
        # readings after the cluster, whenever they occur (a gap may
        # separate them from the spike)
        before = [i for i in idx if ts[i] < ts[cl[0]]]
        if len(before) < 3:
            continue
        after = [logv[i] for i in idx if ts[i] > ts[cl[-1]]][:5]
        if len(after) < 3:
            continue
        if median(after) > early + 0.30:
            continue
        return ts[cl[0]]
    return None


def rule_c_tail(ts, logv, active, glitch, keep, wins, early):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings (glitches excluded), whose midpoint-to-end
    gap is under 7 days.  The departure is located on the smoothed
    window levels so daily/weekly cycles do not break it.  Returns
    True when C applies.

    A restart transient (elevated readings decaying back), a return to
    an earlier high regime, or a lone glitch does not trigger C."""
    if len(wins) < 4:
        return False
    base = early
    # Last window whose level is still at baseline.
    last_base = -1
    for w_i, w in enumerate(wins):
        if w[1] <= base + 0.15:
            last_base = w_i
    if last_base < 0 or last_base >= len(wins) - 1:
        return False
    tail_start = wins[last_base][3]  # end time of the last baseline window
    elev = [i for i in range(len(ts))
            if keep[i] and ts[i] > tail_start and logv[i] > base + 0.30]
    if not (2 <= len(elev) <= 5):
        return False
    # The elevated readings must stay up, not decay back to baseline.
    if logv[elev[-1]] < base + 0.20:
        return False
    # Not a return to an earlier high regime.
    tail_level = median([logv[i] for i in elev])
    for w in wins[:last_base + 1]:
        if w[1] > tail_level - 0.25:
            return False
    # Time condition: last active timestamp minus the midpoint between
    # the last pre-departure active timestamp and the first elevated
    # tail timestamp (full active set, glitches kept) is under 7 days.
    full = [i for i in range(len(ts)) if active[i]]
    first_elev = elev[0]
    pre = [i for i in full if ts[i] < ts[first_elev]]
    if not pre:
        return False
    mid = 0.5 * (ts[pre[-1]] + ts[first_elev])
    return (ts[full[-1]] - mid) < 7.0


# ------------------------------------------------------------- classify

def classify(ts, vs):
    """Return (label, onset_time_or_None)."""
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    logv = [math.log(v) if v > 0 else -30.0 for v in vs]

    floor = detect_floor(logv)
    active = [not f for f in floor]
    glitch = mark_glitches(ts, logv, active)
    trans = mark_transients(ts, logv, active)
    act_idx = [i for i in range(n) if active[i]]

    # Rules A and B take precedence regardless of shape.
    if len(act_idx) < 15:
        return "insufficient_data", None
    span = ts[act_idx[-1]] - ts[act_idx[0]]
    if span < 14.0:
        return "insufficient_data", None

    keep = [active[i] and not glitch[i] and not trans[i]
            for i in range(n)]
    # A strong daily / weekly cycle needs high-quantile window levels
    # (phase-robust); without one, medians are safer (transient-robust).
    q = 0.85 if cycle_present(ts, logv, active) else 0.5
    wins = window_levels(ts, logv, keep, q)
    if len(wins) < 2:
        return "insufficient_data", None
    t_first, t_last = ts[act_idx[0]], ts[act_idx[-1]]
    early_w = [w[1] for w in wins
               if w[0] <= t_first + 0.25 * (t_last - t_first)]
    late_w = [w[1] for w in wins
              if w[0] >= t_last - 0.25 * (t_last - t_first)]
    if not early_w:
        early_w = [wins[0][1]]
    if not late_w:
        late_w = [wins[-1][1]]
    # drop a window that sits far above the rest of its end group: a
    # spike or transient contaminating one window must not set the
    # baseline for that end
    def end_level(ws):
        lo = min(ws)
        core = [w for w in ws if w <= lo + 0.35] or [lo]
        return median(core)
    early = end_level(early_w)
    late = end_level(late_w)
    t_end = ts[act_idx[-1]]

    # Spike: a multi-reading, multi-day elevation that recovers.
    # A spike returns to the early level; a slow rise with a cycle
    # makes cycle peaks cross the spike threshold, so the spike test
    # is skipped when the late window level is far above the early
    # one (a sustained rise).  The window levels are used because
    # raw medians are phase-biased when sampling clusters by phase.
    if late - early <= 0.50:
        spike_t = find_spike(ts, logv, keep, early)
        if spike_t is not None:
            return "spike_recovery", round(spike_t, 4)

    # Rule C comes before the confirmed-change check: a departure
    # that is only 2-5 elevated readings at the very end is not
    # enough evidence for a change, even if a breakpoint fit can be
    # drawn through the baseline readings that precede it.
    if rule_c_tail(ts, logv, active, glitch, keep, wins, early):
        return "insufficient_data", None

    # Confirmed change needs >= 7 post-onset readings spanning >= 14d.
    # Find the breakpoint; validate it meets the confirmation counts.
    bp = breakpoint_fit(wins)
    confirmed = None
    if bp is not None and late - early > CHANGE_MIN:
        s, tau, _ = bp
        post = [i for i in act_idx if ts[i] >= tau]
        pre = [i for i in act_idx if ts[i] < tau]
        if (len(pre) >= 6 and len(post) >= 7
                and pre and post
                and ts[pre[-1]] - ts[pre[0]] >= 10.0
                and ts[post[-1]] - ts[post[0]] >= 14.0):
            confirmed = (tau, pre, post)

    if confirmed is not None:
        tau, pre, post = confirmed
        pre_level = local_level(ts, logv, keep, ts[0], tau, q=0.85)
        post_level = local_level(ts, logv, keep, tau, t_end + 1e-9, q=0.85)
        if pre_level is None:
            pre_level = early
        if post_level is None:
            post_level = late
        st, sv = smooth_levels(ts, logv, keep, q)
        # Candidate step onset.  With a cycle, use the smoothed level
        # (raw readings swing with the cycle and push the crossing
        # late); without one, the raw-reading crossing is exact and
        # the smoothed one leads by the smoothing width.
        if q > 0.5:
            step_on = step_onset_s(st, sv, pre_level, post_level, tau)
        else:
            step_on = tau
        if step_on == tau:
            step_on = step_onset(ts, logv, keep, pre_level, post_level,
                                 tau, ts[0], t_end)
        # Rise vs step: is the level still climbing after the change
        # has settled?  Anchoring on the step onset (not the coarse
        # breakpoint) keeps the change itself out of the comparison;
        # fall back to the breakpoint anchor when the post-onset
        # segment is too short to judge.
        rise = post_end_rise(st, sv, step_on, t_end)
        if rise is None:
            rise = post_end_rise(st, sv, tau, t_end)
        if rise is None:
            rise = 0.0
        lo = max(ts[0], tau - 12.0)
        hi = min(t_end, tau + 12.0)
        if rise > RISE_END_SLOPE:
            # Raw readings respond immediately and time a clean rise
            # exactly; under a cycle they fire on a peak plus noise,
            # so there the smoothed level is used instead.
            if q > 0.5:
                onset = rise_onset_record(st, sv, tau, ts[0])
            else:
                onset = rise_onset_record_raw(ts, logv, keep, tau, q)
                if onset == tau:
                    onset = rise_onset_record(st, sv, tau, ts[0])
            if onset == tau:
                onset = refine_rise_onset(ts, logv, keep, tau, lo, hi)
            return "sustained_rise", round(onset, 4)
        return "step_stable", round(step_on, 4)

    # No confirmed change and no spike: flat.
    return "no_change", None


# ------------------------------------------------------------------ I/O

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    stems = sorted(f[:-3] for f in os.listdir(in_dir)
                   if f.endswith(".in")) if os.path.isdir(in_dir) else []
    if not stems:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    for stem in stems:
        with open(os.path.join(in_dir, stem + ".in"),
                  encoding="utf-8") as fh:
            data = json.loads(fh.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
