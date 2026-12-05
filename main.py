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

# Fitted by tools/fit.py on the 12 practice weeks (l2 0.1, standardised features).
MEAN = [-3.29394, 0.0127981, 0.0137562, 0.45809, 0.667311, -0.515982, -3.09134, 2.51054,
        0.127312, 0.00137272, -0.277631, -0.000596212, 0.00362795, 4.68528, -3.39019, 3.57277]
STD = [1.86274, 0.134928, 0.098062, 0.208693, 0.801776, 0.626254, 0.583122, 0.58643,
       0.333322, 0.0645251, 0.884911, 0.13113, 0.0178744, 1.51565, 1.58779, 1.58174]
WEIGHTS = [-7.34538, -0.0591115, -1.22045, 2.20479, -0.230893, -0.276317, 1.96538, 0.676159,
           0.403864, 0.0105675, -0.472632, -0.464108, 0.771096, 0.216649, 1.38835, 1.11843,
           0.485332]  # bias first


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
        return 3
    if drift < 1.10:
        return 4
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
            math.log(g["days_since_release"])]


def score(x):
    z = WEIGHTS[0]
    for i, v in enumerate(x):
        z += WEIGHTS[i + 1] * (v - MEAN[i]) / STD[i]
    return z


def rank(snap):
    games = snap["games"]
    drift = platform_drift(games)
    k = picks_for(drift)
    cands = [(score(features(g, drift)), g["id"]) for g in games if g["visits"] < ELIGIBLE]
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
