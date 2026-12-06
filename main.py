import json, os
from math import log, log1p
from statistics import median

def slope(ys):
    m = (len(ys) - 1) / 2
    return sum((i - m) * y for i, y in enumerate(ys)) / sum((i - m) ** 2 for i in range(len(ys)))

def rank(games):
    rs = [sum(d[7:]) / sum(d[:7]) for g in games if g["visits"] >= 25000 and sum((d := g["daily_visits"])[:7]) and d[7:]]
    drift = median(rs) - 1 if len(rs) > 4 else 0
    def score(g):
        age = g["days_since_release"]
        d = g["daily_visits"][-age:]
        if age < 5 or max(b / (a + 1) for a, b in zip(d, d[1:])) > 4:
            return -99
        return log(median(d[-3:]) * g["avg_session_min"] ** .5 / (100000 - g["visits"]) + 1e-9) + 24 * slope([log1p(x) for x in d])
    k = [0, 2, 5, 10][sum(drift > t for t in (-.11, -.015, .1))]
    return [g["id"] for g in sorted((g for g in games if g["visits"] < 25000), key=score, reverse=True)[:k]]

os.makedirs("/output", exist_ok=True)
for name in os.listdir("/input"):
    if name.endswith(".in"):
        try:
            ranked = rank(json.load(open("/input/" + name, "rb"))["games"])
        except Exception:
            ranked = []
        json.dump(ranked, open("/output/" + name[:-3] + ".out", "w"))
