"""Fit main.py's logistic regression on the practice weeks.

Usage: python3 tools/fit.py <kit>/examples/reference [l2] [decay]
Prints the fitted constants, each week's in-sample score and a
leave-one-week-out evaluation."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import main as M  # noqa: E402


def load(ref):
    weeks = []
    for name in sorted(os.listdir(ref)):
        if not (name.startswith("p") and name.endswith(".in")):
            continue
        wid = name[:-3]
        snap = json.load(open(os.path.join(ref, name)))
        out = json.load(open(os.path.join(ref, wid + ".out")))
        weeks.append((wid, snap, out["breakouts"]))
    return weeks


def week_rows(snap, breakouts):
    drift = M.platform_drift(snap["games"])
    br = set(breakouts)
    rows = [(g["id"], M.features(g, drift), 1.0 if g["id"] in br else 0.0)
            for g in snap["games"] if g["visits"] < M.ELIGIBLE]
    return drift, rows


def solve(a, b):
    n = len(b)
    a = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p] = a[p], a[c]
        for r in range(n):
            if r != c and a[r][c]:
                f = a[r][c] / a[c][c]
                for k in range(c, n + 1):
                    a[r][k] -= f * a[c][k]
    return [a[i][n] / a[i][i] for i in range(n)]


def fit(rows, l2):
    k = len(rows[0][1])
    mean = [sum(r[1][j] for r in rows) / len(rows) for j in range(k)]
    std = [math.sqrt(sum((r[1][j] - mean[j]) ** 2 for r in rows) / len(rows)) or 1.0
           for j in range(k)]
    xs = [[1.0] + [(r[1][j] - mean[j]) / std[j] for j in range(k)] for r in rows]
    ys = [r[2] for r in rows]
    w = [0.0] * (k + 1)
    for _ in range(50):
        grad = [l2 * w[j] if j else 0.0 for j in range(k + 1)]
        hess = [[(l2 if i == j and i else 0.0) for j in range(k + 1)] for i in range(k + 1)]
        for x, y in zip(xs, ys):
            z = sum(wi * xi for wi, xi in zip(w, x))
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            q = p * (1 - p)
            for i in range(k + 1):
                grad[i] += (p - y) * x[i]
                qi = q * x[i]
                for j in range(i, k + 1):
                    hess[i][j] += qi * x[j]
        for i in range(k + 1):
            for j in range(i):
                hess[i][j] = hess[j][i]
        step = solve(hess, grad)
        w = [wi - si for wi, si in zip(w, step)]
        if max(abs(s) for s in step) < 1e-9:
            break
    return mean, std, w


def ndcg(picks, breakouts):
    t = set(breakouts)
    if not t:
        return 1.0 if not picks else 0.0
    gain = sum(1 / math.log2(i + 2) for i, p in enumerate(picks) if p in t)
    n = max(len(picks), min(len(t), 10))
    return gain / sum(1 / math.log2(i + 2) for i in range(n))


def evaluate(model, week):
    M.MEAN, M.STD, M.WEIGHTS = model
    wid, snap, br = week
    return ndcg(M.rank(snap), br)


def main():
    ref = sys.argv[1]
    l2 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    if len(sys.argv) > 3:
        M.DECAY = float(sys.argv[3])
    weeks = load(ref)
    data = {w[0]: week_rows(w[1], w[2]) for w in weeks}
    allrows = [r for w in weeks for r in data[w[0]][1]]
    model = fit(allrows, l2)
    print("in-sample:")
    tot = 0.0
    for w in weeks:
        s = evaluate(model, w)
        tot += s
        print(f"  {w[0]} drift={data[w[0]][0]:.3f} breakouts={len(w[2]):2d} score={s:.3f}")
    print(f"  mean {tot / len(weeks):.4f}")
    print("leave-one-week-out:")
    tot, passed = 0.0, 0
    for w in weeks:
        rows = [r for v in weeks if v[0] != w[0] for r in data[v[0]][1]]
        s = evaluate(fit(rows, l2), w)
        tot += s
        passed += s >= 0.4 if w[2] else s == 1.0
        print(f"  {w[0]} score={s:.3f}")
    print(f"  mean {tot / len(weeks):.4f} passed {passed}/{len(weeks)}")
    mean, std, w = model
    r = lambda xs: "[" + ", ".join(f"{x:.6g}" for x in xs) + "]"
    print(f"MEAN = {r(mean)}\nSTD = {r(std)}\nWEIGHTS = {r(w)}")


if __name__ == "__main__":
    main()
