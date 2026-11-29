"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from the .in file
in MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR.

Method (all levels in log space, robust medians throughout):
  1. Split "floor" readings (low values logged while the sensor is
     inactive) from "active" readings at the lowest large log-gap in the
     sorted values, guarded so a genuine level step is never mistaken
     for the floor.
  2. Flag isolated glitches against a local median; they still count as
     active readings for the data rules but never move a level estimate.
  3. Rules A (fewer than 15 active readings) and B (active span under
     14 days) give insufficient_data.
  4. A level curve (daily medians, then a 7-day rolling median) tracks the
     baseline.  The starting level and its noise come from the raw values
     of the first days.  The first departure above the starting level is
     found; a departure that fades within days is a restart transient and
     is ignored.  The post-onset shape (keeps rising / plateaus /
     recovers) picks sustained_rise, step_stable or spike_recovery.  A
     departure that cannot be confirmed (too few post-onset readings, or
     too short a post-onset span) is insufficient data, unless the tail
     elevation decays again (transient) or returns to an earlier level,
     in which case it is no change.
  5. Onset is the midpoint of the bracketing readings for a step or
     spike (split at half the level jump), and a flat-then-rising
     changepoint fit for a sustained rise.
"""

import bisect
import json
import math
import os

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

# A log-gap counts as a floor/active split when the ratio exceeds this.
FLOOR_GAP = 1.4
# The lower cluster must sit this far below the upper cluster's median.
FLOOR_RATIO = 0.5
# A reading is a glitch when it sits this far above its local median.
GLITCH_FACTOR = 3.0
# A level departure counts when the curve exceeds the starting level by
# this much (log units), or more when the start itself is noisy.
MIN_DEPARTURE_LOG = 0.14
# Rolling level window, in days (averages out daily/weekly cycles).
LEVEL_WINDOW_DAYS = 7.0
# A spike counts as recovered when the end level has come back at least
# this far toward the starting level, relative to the peak.
RECOVERY_RATIO = 0.7


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def split_floor(values):
    """Return the indices of the active readings.

    Floor readings cluster at a very low level; active readings sit at the
    operating baseline.  The split is the lowest log-gap in the sorted
    values whose ratio is large and whose lower side sits well below the
    upper side's median, so a genuine step between two operating levels
    is never mistaken for the floor.  With no such gap every reading is
    active.
    """
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    for i in range(len(sv) - 1):
        if sv[i] <= 0 or sv[i + 1] / sv[i] <= FLOOR_GAP:
            continue
        if i + 1 < 2 or i + 1 > n - 2:
            continue
        # The upper side must be the active mass, not a handful of high
        # outliers (a spike or glitches): it needs a real share of the
        # readings, or the split would discard the whole baseline.
        if len(sv) - (i + 1) < max(5, int(0.1 * n)):
            continue
        upper = sv[i + 1:]
        if sv[i] < FLOOR_RATIO * median(upper):
            thr = sv[i]
            return [j for j in range(n) if values[j] > thr]
    return list(range(n))


def mark_glitches(times, values):
    """Flag isolated readings far above (or below) their local median.

    A glitch is a single reading whose neighbours sit near the local
    median while it does not.  Neighbours are taken by index (a few
    readings either side), so this stays linear in the number of
    readings.  Returns a set of positions.
    """
    m = len(times)
    logs = [math.log(v) if v > 0 else 0.0 for v in values]
    glitch = set()
    for i in range(m):
        neigh = [logs[j] for j in range(max(0, i - 5), min(m, i + 6))
                 if j != i and abs(times[j] - times[i]) <= 10.0]
        if len(neigh) < 3:
            continue
        med = median(neigh)
        if abs(logs[i] - med) > math.log(GLITCH_FACTOR):
            near = [logs[j] for j in range(max(0, i - 2), min(m, i + 3))
                    if j != i and abs(times[j] - times[i]) <= 3.0]
            if near and max(abs(x - med) for x in near) < math.log(1.6):
                glitch.add(i)
    return glitch


def level_curve(times, logs):
    """Daily medians, then a rolling median over LEVEL_WINDOW_DAYS.

    Returns (centers, levels): one entry per day that holds readings.
    The rolling window widens until it holds at least three daily values.
    """
    if not times:
        return [], []
    t0 = times[0]
    days = {}
    for t, x in zip(times, logs):
        d = int((t - t0) // 1.0)
        days.setdefault(d, []).append(x)
    ds = sorted(days)
    dmed = [median(days[d]) for d in ds]
    centers = [t0 + d + 0.5 for d in ds]
    half = LEVEL_WINDOW_DAYS / 2.0
    levels = []
    for i, c in enumerate(centers):
        w = half
        while True:
            lo = bisect.bisect_left(centers, c - w)
            hi = bisect.bisect_right(centers, c + w)
            win = dmed[lo:hi]
            if len(win) >= 3 or w > 60.0:
                break
            w *= 2.0
        levels.append(median(win))
    return centers, levels


def line_fit(xs, ys):
    """Least-squares line (slope, intercept) through (xs, ys)."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return slope, my - slope * mx


def rise_onset(centers, curve, t_cross, base):
    """Changepoint between a flat pre-level and a rising post-line.

    Scans candidate onsets around the crossing and picks the one whose
    flat-before / line-after model fits the level curve best.
    """
    return changepoint_onset(centers, curve, t_cross, "rise")


def step_onset(centers, curve, t_cross, base):
    """Changepoint between two flat levels (a step).

    Scans candidate onsets around the crossing and picks the one whose
    flat-before / flat-after model fits the level curve best.  Used to
    locate the real step when the crossing itself fired early on noise.
    """
    return changepoint_onset(centers, curve, t_cross, "step")


def changepoint_onset(centers, curve, t_cross, mode):
    pts = [(c, x) for c, x in zip(centers, curve)
           if t_cross - 35.0 <= c <= t_cross + 28.0]
    if len(pts) < 6:
        return t_cross
    best = None
    for ci in range(len(pts)):
        tau = pts[ci][0]
        if tau < t_cross - 28.0 or tau > t_cross + 21.0:
            continue
        pre = [x for c, x in pts if c < tau]
        post = [(c, x) for c, x in pts if c >= tau]
        if len(pre) < 3 or len(post) < 3:
            continue
        pm = median(pre)
        if mode == "rise":
            slope, icept = line_fit([c for c, _ in post],
                                    [x for _, x in post])
            cost = sum(abs(x - pm) for x in pre)
            cost += sum(abs(x - (slope * c + icept)) for c, x in post)
        else:
            qm = median([x for _, x in post])
            cost = sum(abs(x - pm) for x in pre)
            cost += sum(abs(x - qm) for _, x in post)
        if best is None or cost < best[0]:
            best = (cost, tau)
    return best[1] if best else t_cross


def classify(timestamps, values):
    n = len(timestamps)
    if n < 4:
        return ("insufficient_data", None)
    active = split_floor(values)
    at = [timestamps[i] for i in active]
    av = [values[i] for i in active]
    m = len(at)
    # Rule A: fewer than 15 active readings (glitches count).
    if m < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days (glitches count as timestamps).
    if at[-1] - at[0] < 14.0:
        return ("insufficient_data", None)

    glitch = mark_glitches(at, av)
    clean = [i for i in range(m) if i not in glitch]
    ct = [at[i] for i in clean]
    cv = [av[i] for i in clean]
    clog = [math.log(v) if v > 0 else 0.0 for v in cv]
    if len(ct) < 15:
        return ("insufficient_data", None)

    centers, curve = level_curve(ct, clog)
    if len(centers) < 5:
        return ("no_change", None)
    span = centers[-1] - centers[0]

    # Starting level and its noise, from the level curve over the first
    # days (the smoothed curve is stable even where readings are sparse;
    # raw values in the first days can be a handful of noisy draws).
    bw = max(14.0, min(21.0, 0.25 * span))
    first = [x for c, x in zip(centers, curve) if c - centers[0] <= bw]
    if len(first) < 3:
        first = curve[:3]
    base = median(first)
    mad = median([abs(x - base) for x in first])
    delta = max(MIN_DEPARTURE_LOG, 2.5 * max(mad, 0.02))

    # First persistent departure above base + delta.  A departure that
    # fades back within 10 days is a restart transient: skip it.  A
    # single curve point above the line is noise, not a departure: the
    # next point (when it is close by) must be above it too.
    dep = None
    for i in range(len(centers)):
        if curve[i] <= base + delta:
            continue
        if (i + 1 < len(centers)
                and centers[i + 1] - centers[i] <= 7.0
                and curve[i + 1] <= base + delta):
            continue
        later = [x for c, x in zip(centers, curve)
                 if centers[i] + 10.0 <= c <= centers[i] + 14.0]
        if not later:
            # No readings in the 10-14 day window (a gap): use the
            # next readings after it instead.
            later = [x for c, x in zip(centers, curve)
                     if c > centers[i] + 10.0][:3]
        if later and max(later) <= base + delta / 2.0:
            continue
        dep = i
        break
    if dep is None:
        return ("no_change", None)
    t_cross = centers[dep]
    l_cross = curve[dep]

    # Level just after the crossing, for the shape and the onset split.
    post_win = [x for c, x in zip(centers, curve)
                if t_cross <= c <= t_cross + 7.0]
    post_level = median(post_win) if post_win else l_cross

    # Classify the post-onset shape, and estimate the onset, before the
    # confirmation check: the confirmation spans are measured around the
    # estimated onset, not the (smeared) crossing of the level curve.
    # Peak is the median of the three highest curve values, so a single
    # overshoot point cannot pose as a spike.  Its position is the
    # first centre at that level.
    top = sorted(curve)[-3:]
    peak = median(top)
    peak_pos = next(i for i, x in enumerate(curve) if x >= peak - 0.05)
    tail_n = max(1, len(curve) // 5)
    end_level = median(curve[-tail_n:])
    # Bracketing readings at half the level jump, for step/spike onset.
    # The changepoint fit locates the real step (the crossing itself can
    # fire early on noise); a spike rises sharply, so its bracket is
    # taken around the crossing instead.  The first reading above the
    # split must be followed by more elevated readings, so a lone blip
    # cannot set the onset.
    thr = base + 0.5 * (post_level - base)

    def bracket(ref_time):
        t_lo = None
        for t, x in zip(ct, clog):
            if t <= ref_time and x <= thr:
                t_lo = t
        if t_lo is None:
            t_lo = ct[0]
        t_hi = None
        for k in range(len(ct)):
            if ct[k] > t_lo and clog[k] > thr:
                nxt = clog[k + 1:k + 4]
                if sum(1 for x in nxt if x > thr) >= 2 or len(nxt) < 2:
                    t_hi = ct[k]
                    break
        if t_hi is None:
            t_hi = ct[-1]
        return 0.5 * (t_lo + t_hi)

    # Spike: the level peaks mid-series and comes most of the way back.
    # The fall from the peak to the end must be real (a step with a
    # brief overshoot also peaks and settles, but only a little).  The
    # spike's onset is where the curve makes its largest jump, not the
    # first threshold crossing, which a slow pre-spike wander can fire.
    if (peak - base > 0.35
            and peak - end_level > 0.35
            and end_level - base < RECOVERY_RATIO * (peak - base)
            and centers[peak_pos] < centers[0] + 0.8 * span):
        jump_i = None
        jump = 0.0
        for i in range(1, len(centers)):
            if centers[i] < t_cross - 7.0:
                continue
            d = curve[i] - curve[i - 1]
            if d > jump:
                jump = d
                jump_i = i
        ref = centers[jump_i] if jump_i is not None else t_cross
        label, onset = "spike_recovery", bracket(ref)
    else:
        # Sustained rise vs step: compare the level just after the
        # change with the level at the end.  A rise keeps climbing (even
        # a slowing one gains more than a tenth of a log unit); a step
        # with a ramp climbs into its plateau and then stops.
        post_pts = [x for c, x in zip(centers, curve)
                    if c >= t_cross + 14.0]
        post_start = median(post_pts[:3]) if post_pts else post_level
        if end_level - post_start > 0.15:
            onset = rise_onset(centers, curve, t_cross, base)
            label, onset = "sustained_rise", onset
        else:
            # Step: the level jumps and then stays on the new plateau.
            label, onset = "step_stable", bracket(step_onset(
                centers, curve, t_cross, base))

    # Confirmation: at least 6 active readings strictly before onset
    # spanning at least 10 days, and at least 7 at or after onset
    # spanning at least 14 days.
    pre = [x for x in at if x < onset]
    post = [x for x in at if x >= onset]
    pre_span = (pre[-1] - pre[0]) if len(pre) >= 2 else 0.0
    post_span = (post[-1] - post[0]) if len(post) >= 2 else 0.0
    if len(pre) < 6 or pre_span < 10.0 or len(post) < 7 or post_span < 14.0:
        # A departure that cannot be confirmed.  A tail elevation that
        # decays again is a restart transient; one that returns to an
        # earlier level is a return, not a change.
        if curve and max(curve[-3:]) - curve[-1] > 0.25:
            return ("no_change", None)
        if abs(median(curve[-3:]) - base) < 0.15:
            return ("no_change", None)
        return ("insufficient_data", None)
    return (label, onset)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    for name in in_files:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        timestamps = data["timestamps"]
        values = data["values"]
        label, onset = classify(timestamps, values)
        if label not in CHANGES:
            onset = None
        if onset is not None:
            onset = min(max(onset, timestamps[0]), timestamps[-1])
        out = {"label": label, "onset_time": onset}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
