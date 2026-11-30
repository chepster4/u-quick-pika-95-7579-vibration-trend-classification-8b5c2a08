"""Vibration trend classifier: log-space floor filter, changepoint, shape rules.

Reads $MAKEFUN_INPUT_DIR/<id>.in, writes $MAKEFUN_OUTPUT_DIR/<id>.out.
Labels: sustained_rise | step_stable | spike_recovery | no_change |
insufficient_data. Stdlib only, deterministic, O(N log N).

Judge logic: work in log10; drop low inactive floor readings; best
two-segment changepoint; a continuous hinge (flat then rising line) tests
for a gradual rise; the post-onset shape (plateau / still rising / back to
baseline) picks step vs rise vs spike; rules A/B/C give insufficient_data.
Onset is the midpoint of the readings bracketing the change, the bin edge
where a long ramp starts, or, for a rise, the last time the series sat at
baseline before staying above it.
"""
import json
import math
import os


def med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else (a[n // 2 - 1] + a[n // 2]) / 2


def act(t, y):
    # Drop low inactive floor readings: biggest gap in the lower half of
    # log values, only when the low cluster is really low (median <= -0.85).
    s = sorted(y)
    n = len(s)
    g = 0.0
    j = -1
    for i in range(n - 1):
        if i + 1 > n // 2:
            break
        if s[i + 1] - s[i] > g:
            g, j = s[i + 1] - s[i], i
    if g >= 0.15 and j >= 0 and med(s[:j + 1]) <= -0.85:
        h = (s[j] + s[j + 1]) / 2
        return [(a, b) for a, b in zip(t, y) if b > h]
    return list(zip(t, y))


def dg(a):
    # Drop isolated points whose two neighbours agree with each other.
    n = len(a)
    if n < 4:
        return a
    out = []
    for i in range(n):
        if i == 0:
            nb = (a[1][1], a[2][1])
        elif i == n - 1:
            nb = (a[n - 2][1], a[n - 3][1])
        else:
            nb = (a[i - 1][1], a[i + 1][1])
        if abs(a[i][1] - med(nb)) > 0.45 and abs(nb[0] - nb[1]) < 0.25:
            continue
        out.append(a[i])
    return out


def classify(t, v):
    y = [math.log10(x) for x in v]
    raw = act(t, y)
    # Rules A/B take precedence over any shape.
    if len(raw) < 15 or raw[-1][0] - raw[0][0] < 14:
        return "insufficient_data", None
    a = dg(raw)
    if len(a) < 15:
        a = raw
    n = len(a)
    ts = [p[0] for p in a]
    ys = [p[1] for p in a]
    # Prefix sums for O(1) segment fits.
    P = [0.0]
    Q = [0.0]
    T = [0.0]
    T2 = [0.0]
    TY = [0.0]
    for u, w in a:
        P.append(P[-1] + w)
        Q.append(Q[-1] + w * w)
        T.append(T[-1] + u)
        T2.append(T2[-1] + u * u)
        TY.append(TY[-1] + u * w)

    def C(l, r):
        m = r - l
        s = P[r] - P[l]
        return (Q[r] - Q[l]) - s * s / m, s / m

    def slope(l, r):
        m = r - l
        st = T[r] - T[l]
        st2 = T2[r] - T2[l]
        sy = P[r] - P[l]
        sty = TY[r] - TY[l]
        den = m * st2 - st * st
        return (m * sty - st * sy) / den if abs(den) > 1e-12 else 0.0

    # Best two-segment constant fit (step model) and continuous hinge (rise).
    bestA = None
    bestH = None
    Sy = P[n]
    Syy = Q[n]
    for k in range(6, n - 6):
        sa, ma = C(0, k)
        sb, mb = C(k, n)
        s = sa + sb
        if bestA is None or s < bestA[0]:
            bestA = (s, k, ma, mb)
        tk = ts[k]
        m2 = n - k
        Su = (T[n] - T[k]) - m2 * tk
        Su2 = (T2[n] - T2[k]) - 2 * tk * (T[n] - T[k]) + m2 * tk * tk
        Suy = (TY[n] - TY[k]) - tk * (P[n] - P[k])
        den = n * Su2 - Su * Su
        if abs(den) < 1e-9:
            continue
        b = (Sy * Su2 - Suy * Su) / den
        sl = (n * Suy - Su * Sy) / den
        sse = Syy - b * Sy - sl * Suy
        if bestH is None or sse < bestH[0]:
            bestH = (max(sse, 0.0), k, sl)
    sA, kA, pre, post = bestA
    d = post - pre
    sig = math.sqrt(max(sA, 0.0) / max(n - 2, 1))
    se = sig * math.sqrt(1.0 / kA + 1.0 / (n - kA))
    tst = abs(d) / se if se > 0 else 99.0
    jmp = med(ys[kA:kA + 7]) - med(ys[max(0, kA - 7):kA])
    base = sorted(ys)[min(n - 1, n // 4)]
    dif = [ys[i + 1] - ys[i] for i in range(n - 1)]
    mdif = med(dif)
    sgd = 1.4826 * med([abs(x - mdif) for x in dif]) / math.sqrt(2)
    dl = max(0.07, 2 * sgd)
    span = ts[-1] - ts[0]
    w = max(1.0, span / 45)
    bd = {}
    for u, ww in a:
        bd.setdefault(int((u - ts[0]) // w), []).append(ww)
    keys = sorted(bd)
    bm = {k: med(bd[k]) for k in keys}

    def mid(k):
        return round((ts[k - 1] + ts[k]) / 2, 4)

    def rise_onset():
        # Last binned median at baseline before staying above it, refined
        # with a 5-reading rolling median around the crossing.
        last = None
        for k in keys:
            if bm[k] < base + dl:
                last = k
        if last is None:
            return round(ts[0], 4)
        nxt = [k for k in keys if k > last]
        if not nxt:
            return round(ts[-1], 4)
        t0 = ts[0] + last * w + w
        t1 = ts[0] + nxt[0] * w
        best = None
        for i in range(2, n - 2):
            if t0 - 2 * w <= ts[i] <= t1 + 2 * w:
                if med(ys[i - 2:i + 3]) < base + dl:
                    best = i
        if best is not None:
            c0 = round((ts[best] + ts[best + 1]) / 2, 4)
        else:
            c0 = round((t0 + t1) / 2, 4)
        # Extrapolate the local rise line back to baseline when the slope
        # over the last 7 days is significant: a slow rise crosses a
        # fixed threshold days after it really starts.
        pts = [(tt, yy) for tt, yy in a if c0 - 7 <= tt <= c0]
        if len(pts) >= 6:
            mt = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            sxx = sum((p[0] - mt) ** 2 for p in pts)
            if sxx > 0:
                sl = sum((p[0] - mt) * (p[1] - my) for p in pts) / sxx
                res = sum((p[1] - (my + sl * (p[0] - mt))) ** 2
                          for p in pts)
                sg = math.sqrt(res / max(1, len(pts) - 2))
                se = sg / math.sqrt(sxx)
                if sl > 0 and sl > 2 * se:
                    tx = c0 - (my + sl * (c0 - mt) - base) / sl
                    if c0 - 8 <= tx < c0:
                        return round(tx, 4)
        return c0

    def step_onset():
        # Walk back from the split on binned medians; a ramp spanning
        # 2+ bins starts at the bin edge, an abrupt step at the midpoint.
        thr = pre + max(0.15 * d, 2.5 * sgd)
        kb = int((ts[kA] - ts[0]) // w)
        b = kb
        below = None
        while b >= 0:
            if b in bm and bm[b] <= thr:
                below = b
                break
            b -= 1
        if below is not None:
            trans = sum(1 for k in keys if below < k < kb)
            if trans >= 2:
                return round(ts[0] + (below + 1) * w, 4)
        return mid(kA)

    # 1. Sustained rise: hinge beats the step model, keeps rising, and is
    #    confirmed (enough post-onset readings spanning enough days).
    if bestH is not None:
        sH, kH, slH = bestH
        tot = slH * (ts[-1] - ts[kH])
        if (slH > 0 and tot >= 0.15 and sH < 0.9 * sA
                and n - kH >= 7 and ts[-1] - ts[kH] >= 14):
            # A long ramp that flattens out is a step, not a rise: the end
            # slope collapses relative to the hinge slope.
            if (slope(n - max(7, n // 4), n) < 0.15 * slH
                    and post - base > 0.1):
                if d >= 0.055 and tst >= 4 and jmp >= 0.045:
                    return "step_stable", step_onset()
            return "sustained_rise", rise_onset()
    # Recurring operating levels (only for a confirmed change: the split
    # of a tail-only departure is not the onset). After the onset the
    # series must not dip below the mid-level and come back up again.
    midlv = (pre + post) / 2
    seen_lo = False
    recur = False
    kb = int((ts[kA] - ts[0]) // w)
    for k in keys:
        if k <= kb:
            continue
        if bm[k] < midlv - 0.03:
            seen_lo = True
        elif seen_lo and bm[k] > midlv + 0.03:
            recur = True
            break
    if recur and n - kA >= 7 and ts[-1] - ts[kA] >= 14:
        return "no_change", None
    # 2. Rule C: clear departure confined to the last 2-5 readings, too
    #    short to confirm (tail span under 7 days from its midpoint).
    for r in (2, 3, 4, 5):
        if n - r - 15 < 0:
            continue
        if med(ys[n - r:]) - med(ys[n - r - 15:n - r]) >= 0.13:
            if ts[-1] - (ts[n - r - 1] + ts[n - r]) / 2 < 7:
                return "insufficient_data", None
    # 3. Failed confirmation: change too close to the end to judge.
    if n - kA < 7 or ts[-1] - ts[kA] < 14:
        if d >= 0.055 and jmp >= 0.045:
            return "insufficient_data", None
        return "no_change", None
    # 4. Spike: post-onset thirds rise then return most of the way.
    py = ys[kA:]
    m = len(py) // 3
    if m >= 2:
        p1 = sum(py[:m]) / m
        p2 = sum(py[m:2 * m]) / m
        p3 = sum(py[2 * m:]) / len(py[2 * m:])
        peak = max(p1, p2)
        if peak - pre >= 0.15 and p3 < peak - 0.08:
            if (peak - p3) / (peak - pre) >= 0.5:
                return "spike_recovery", mid(kA)
    # 5. Step: sustained level shift, significant and locally abrupt.
    if d >= 0.055 and tst >= 4 and jmp >= 0.045:
        return "step_stable", step_onset()
    # 6. Binned peak scan: a spike whose two-segment split landed at the
    #    recovery instead of the onset.
    meds = [bm[k] for k in keys]
    pk = max(meds)
    if pk - base >= 0.18:
        j = meds.index(pk)
        lo = j
        while lo > 0 and meds[lo - 1] > base + 0.10:
            lo -= 1
        if any(mm < base + 0.12 for mm in meds[j + 1:]) and j - lo >= 1:
            on = ts[0] + keys[lo] * w
            return "spike_recovery", round(max(ts[0], min(on, ts[-1])), 4)
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for fn in sorted(os.listdir(in_dir)):
        if not fn.endswith(".in"):
            continue
        with open(os.path.join(in_dir, fn), encoding="utf-8") as f:
            data = json.load(f)
        lab, onset = classify(data["timestamps"], data["values"])
        with open(os.path.join(out_dir, fn[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": lab, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
