"""Undervisited Radar: rank the games under 25,000 visits likeliest to reach
100,000 visits within 30 days.  Usage: main.py [input_dir] [output_dir]"""
import json
import math
import os
import sys

ELIGIBLE = 25000
TARGET = 100000
DECAY = 0.85
SPIKE_CLIP = 2.5
VIRAL = 1.10  # platform drift from which a week looks viral

# Fitted by tools/fit.py (l2 0.5, standardised features): (means, scales, weights with the
# bias first).  LOW, fitted on the weeks below VIRAL drift, ranks those weeks; ALL, fitted on
# every week without the last feature (spike fading), ranks viral weeks.
LOW = ([-3.41282, -0.000739786, -0.000259545, 0.435963, 0.634193, -0.560692, -3.08989, 2.52072, 0.133913, -9.46e-05, -0.303565, -0.0696283, 0.00130398, 4.69042, -3.38312, 3.57112, 0.0510145],
       [1.82876, 0.132381, 0.0946805, 0.20041, 0.780267, 0.627852, 0.588332, 0.584954, 0.340559, 0.0675715, 0.928092, 0.0681428, 0.0127178, 1.50794, 1.58034, 1.60415, 0.220027],
       [-8.1742, 0.74289, -0.424182, 1.94208, -0.0263821, -0.255835, 0.675087, 0.582145, 0.19875, 0.190182, -1.031, -0.714505, 0.863535, 0.0361525, 1.12007, 1.12888, 0.952931, -1.33135])
ALL = ([-3.29394, 0.0127981, 0.0137562, 0.45809, 0.667311, -0.515982, -3.09134, 2.51054, 0.127312, 0.00137272, -0.277631, -0.000596212, 0.00362795, 4.68528, -3.39019, 3.57277],
       [1.86274, 0.134928, 0.098062, 0.208693, 0.801776, 0.626254, 0.583122, 0.58643, 0.333322, 0.0645251, 0.884911, 0.13113, 0.0178744, 1.51565, 1.58779, 1.58174],
       [-7.05346, 0.295545, -1.12952, 2.00309, -0.190479, -0.316084, 1.70413, 0.649778, 0.390297, 0.00383929, -0.483514, -0.396431, 0.754613, 0.190947, 1.0863, 0.98448, 0.385092])


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2.0


def slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den


def platform_drift(games):
    ratios = []
    for g in games:
        d = g["daily_visits"]
        if g["days_since_release"] > 30 and g["visits"] >= ELIGIBLE and len(d) >= 4:
            h = len(d) // 2
            a, b = sum(d[:h]), sum(d[h:])
            if a > 0:
                ratios.append(b / a)
    if len(ratios) < 5:
        return 1.0
    return median(ratios)


def picks_for(drift):
    if drift < 0.893:
        return 0
    if drift < 0.985:
        return 2
    if drift < VIRAL:
        return 5
    return 10


def clip_spikes(d):
    out = []
    for i, x in enumerate(d):
        m = median(d[max(0, i - 3):i + 4])
        out.append(min(x, SPIKE_CLIP * m) if m > 0 else x)
    return out


def features(g, drift):
    raw = g["daily_visits"]
    n = max(1, min(len(raw), g["days_since_release"]))
    raw = raw[-n:]
    d = clip_spikes(raw)
    logs = [math.log1p(x) for x in d]
    level = median(d[-3:])
    s7 = slope(logs[-7:])
    sall = slope(logs)
    tail = d[-9:]
    rises = sum(1 for a, b in zip(tail, tail[1:]) if b > a) / max(1, len(tail) - 1)
    peak = max(raw)
    spike = math.log1p(peak) - math.log1p(median(raw))
    fade = math.log1p(raw[-1]) - math.log1p(peak)
    fav = math.log((g["favorites"] + 1.0) / (g["visits"] + 1.0))
    sess = math.log(g["avg_session_min"] + 0.5)
    launch = 1.0 if g["days_since_release"] <= 4 else 0.0
    # Spike fading: the peak fell in the last 5 days, at 3x the earlier median,
    # and the last day is already below 70% of it.
    pk = raw.index(peak)
    sfade = 1.0 if (pk and pk >= n - 5 and raw[-1] < 0.7 * peak
                    and peak > 3 * median(raw[:pk])) else 0.0
    ld = math.log(drift)
    # 30-day projection: level grows at the clipped 7-day slope plus the
    # platform drift, with the growth rate decaying each day.
    r = max(-0.3, min(0.6, s7)) + ld / 7.0
    proj, cur = 0.0, max(level, 1.0)
    for _ in range(30):
        cur *= math.exp(r)
        proj += cur
        r *= DECAY
    need = max(TARGET - g["visits"], 1)
    reach = math.log(proj + 1.0) - math.log(need)
    return [reach, s7, sall, rises, spike, fade, fav, sess, launch,
            launch * s7, launch * reach, ld, ld * s7, math.log1p(level),
            math.log(30.0 * level + 1.0) - math.log(need),
            math.log(g["days_since_release"]), sfade]


def score(x, model):
    mean, std, w = model
    return w[0] + sum(wi * (v - m) / s for wi, v, m, s in zip(w[1:], x, mean, std))


def rank(snap):
    games = snap["games"]
    drift = platform_drift(games)
    k = picks_for(drift)
    model = LOW if drift < VIRAL else ALL
    cands = [(score(features(g, drift), model), g["id"]) for g in games if g["visits"] < ELIGIBLE]
    cands.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in cands[:k]]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "/input"
    dst = sys.argv[2] if len(sys.argv) > 2 else "/output"
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(src, name), encoding="utf-8-sig") as f:
            snap = json.load(f)
        with open(os.path.join(dst, name[:-3] + ".out"), "w") as f:
            json.dump({"ranked": rank(snap)}, f)
            f.write("\n")


if __name__ == "__main__":
    main()
