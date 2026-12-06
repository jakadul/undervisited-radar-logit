import json, os, sys
from math import exp, log, log1p

LOW = ([-3.413, -.0007398, -.0002595, .436, .6342, -.5607, -3.09, 2.521, .1339, -9.46e-5, -.3036, -.06963, .001304, 4.69, -3.383, 3.571, .05101],
       [1.829, .1324, .09468, .2004, .7803, .6279, .5883, .585, .3406, .06757, .9281, .06814, .01272, 1.508, 1.58, 1.604, .22],
       [-8.174, .7429, -.4242, 1.942, -.02638, -.2558, .6751, .5821, .1988, .1902, -1.031, -.7145, .8635, .03615, 1.12, 1.129, .9529, -1.331])
ALL = ([-3.294, .0128, .01376, .4581, .6673, -.516, -3.091, 2.511, .1273, .001373, -.2776, -.0005962, .003628, 4.685, -3.39, 3.573],
       [1.863, .1349, .09806, .2087, .8018, .6263, .5831, .5864, .3333, .06453, .8849, .1311, .01787, 1.516, 1.588, 1.582],
       [-7.053, .2955, -1.13, 2.003, -.1905, -.3161, 1.704, .6498, .3903, .003839, -.4835, -.3964, .7546, .1909, 1.086, .9845, .3851])

def median(xs):
    s = sorted(xs)
    m = len(s) // 2
    return (s[m] + s[~m]) / 2

def slope(ys):
    n = len(ys)
    mx = (n - 1) / 2
    my = sum(ys) / n
    return n > 1 and sum((i - mx) * (y - my) for i, y in enumerate(ys)) / sum((i - mx) ** 2 for i in range(n))

def rank(games):
    ratios = []
    for g in games:
        d = g["daily_visits"]
        h = len(d) // 2
        if g["days_since_release"] > 30 and g["visits"] >= 25000 and h > 1 and sum(d[:h]) > 0:
            ratios.append(sum(d[h:]) / sum(d[:h]))
    drift = median(ratios) if len(ratios) > 4 else 1
    mean, std, w = LOW if drift < 1.1 else ALL
    ld = log(drift)
    def score(g):
        age = g["days_since_release"]
        n = max(1, min(len(g["daily_visits"]), age))
        raw = g["daily_visits"][-n:]
        d = [min(x, 2.5 * m) if (m := median(raw[max(0, i - 3):i + 4])) > 0 else x for i, x in enumerate(raw)]
        logs = [log1p(x) for x in d]
        level = median(d[-3:])
        s7 = slope(logs[-7:])
        tail = d[-9:]
        peak = max(raw)
        pk = raw.index(peak)
        launch = age <= 4
        r = max(-.3, min(.6, s7)) + ld / 7
        proj, cur = 0, max(level, 1)
        for _ in range(30):
            cur *= exp(r)
            proj += cur
            r *= .85
        need = log(max(100000 - g["visits"], 1))
        reach = log(proj + 1) - need
        x = [reach, s7, slope(logs),
             sum(b > a for a, b in zip(tail, tail[1:])) / max(1, len(tail) - 1),
             log1p(peak) - log1p(median(raw)),
             log1p(raw[-1]) - log1p(peak),
             log((g["favorites"] + 1) / (g["visits"] + 1)),
             log(g["avg_session_min"] + .5), launch, launch * s7, launch * reach,
             ld, ld * s7, log1p(level), log(30 * level + 1) - need, log(age),
             pk and pk >= n - 5 and raw[-1] < .7 * peak and peak > 3 * median(raw[:pk])]
        return -w[0] - sum(wi * (v - m) / s for wi, v, m, s in zip(w[1:], x, mean, std)), g["id"]
    k = [0, 2, 5, 10][sum(drift >= t for t in (.893, .985, 1.1))]
    return [g["id"] for g in sorted((g for g in games if g["visits"] < 25000), key=score)[:k]]

src, dst = (sys.argv + ["/input", "/output"][len(sys.argv) - 1:])[1:3]
os.makedirs(dst, exist_ok=True)
for name in os.listdir(src):
    if name.endswith(".in"):
        try:
            ranked = rank(json.load(open(f"{src}/{name}", encoding="utf-8-sig"))["games"])
        except:
            ranked = []
        print(json.dumps({"ranked": ranked}), file=open(f"{dst}/{name[:-3]}.out", "w"))
