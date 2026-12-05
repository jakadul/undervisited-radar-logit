import json
import math
import os
import sys

LOW = ([-3.413, -0.0007398, -0.0002595, 0.436, 0.6342, -0.5607, -3.09, 2.521, 0.1339, -9.46e-05, -0.3036, -0.06963, 0.001304, 4.69, -3.383, 3.571, 0.05101],
       [1.829, 0.1324, 0.09468, 0.2004, 0.7803, 0.6279, 0.5883, 0.585, 0.3406, 0.06757, 0.9281, 0.06814, 0.01272, 1.508, 1.58, 1.604, 0.22],
       [-8.174, 0.7429, -0.4242, 1.942, -0.02638, -0.2558, 0.6751, 0.5821, 0.1988, 0.1902, -1.031, -0.7145, 0.8635, 0.03615, 1.12, 1.129, 0.9529, -1.331])
ALL = ([-3.294, 0.0128, 0.01376, 0.4581, 0.6673, -0.516, -3.091, 2.511, 0.1273, 0.001373, -0.2776, -0.0005962, 0.003628, 4.685, -3.39, 3.573],
       [1.863, 0.1349, 0.09806, 0.2087, 0.8018, 0.6263, 0.5831, 0.5864, 0.3333, 0.06453, 0.8849, 0.1311, 0.01787, 1.516, 1.588, 1.582],
       [-7.053, 0.2955, -1.13, 2.003, -0.1905, -0.3161, 1.704, 0.6498, 0.3903, 0.003839, -0.4835, -0.3964, 0.7546, 0.1909, 1.086, 0.9845, 0.3851])


def median(xs):
    s = sorted(xs)
    m = len(s) // 2
    return (s[m] + s[~m]) / 2


def slope(ys):
    n = len(ys)
    if n < 2:
        return 0
    mx = (n - 1) / 2
    my = sum(ys) / n
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / sum((i - mx) ** 2 for i in range(n))


def features(g, drift):
    age = g["days_since_release"]
    n = max(1, min(len(g["daily_visits"]), age))
    raw = g["daily_visits"][-n:]
    d = []
    for i, x in enumerate(raw):
        m = median(raw[max(0, i - 3):i + 4])
        d.append(min(x, 2.5 * m) if m > 0 else x)
    logs = [math.log1p(x) for x in d]
    level = median(d[-3:])
    s7 = slope(logs[-7:])
    tail = d[-9:]
    rises = sum(b > a for a, b in zip(tail, tail[1:])) / max(1, len(tail) - 1)
    peak = max(raw)
    pk = raw.index(peak)
    launch = age <= 4
    ld = math.log(drift)
    r = max(-0.3, min(0.6, s7)) + ld / 7
    proj, cur = 0, max(level, 1)
    for _ in range(30):
        cur *= math.exp(r)
        proj += cur
        r *= 0.85
    need = math.log(max(100000 - g["visits"], 1))
    reach = math.log(proj + 1) - need
    return [reach, s7, slope(logs), rises, math.log1p(peak) - math.log1p(median(raw)),
            math.log1p(raw[-1]) - math.log1p(peak),
            math.log((g["favorites"] + 1) / (g["visits"] + 1)),
            math.log(g["avg_session_min"] + 0.5), launch, launch * s7, launch * reach,
            ld, ld * s7, math.log1p(level), math.log(30 * level + 1) - need, math.log(age),
            pk and pk >= n - 5 and raw[-1] < 0.7 * peak and peak > 3 * median(raw[:pk])]


def rank(games):
    ratios = []
    for g in games:
        d = g["daily_visits"]
        h = len(d) // 2
        if g["days_since_release"] > 30 and g["visits"] >= 25000 and h > 1 and sum(d[:h]) > 0:
            ratios.append(sum(d[h:]) / sum(d[:h]))
    drift = median(ratios) if len(ratios) > 4 else 1
    mean, std, w = LOW if drift < 1.1 else ALL

    def score(g):
        x = zip(w[1:], features(g, drift), mean, std)
        return -w[0] - sum(wi * (v - m) / s for wi, v, m, s in x), g["id"]

    k = [0, 2, 5, 10][sum(drift >= t for t in (0.893, 0.985, 1.1))]
    return [g["id"] for g in sorted((g for g in games if g["visits"] < 25000), key=score)[:k]]


src, dst = (sys.argv[1:] + ["/input", "/output"][len(sys.argv) - 1:])[:2]
os.makedirs(dst, exist_ok=True)
for name in sorted(os.listdir(src)):
    if name.endswith(".in"):
        try:
            with open(os.path.join(src, name), encoding="utf-8-sig") as f:
                ranked = rank(json.load(f)["games"])
        except Exception:
            ranked = []
        with open(os.path.join(dst, name[:-3] + ".out"), "w") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
