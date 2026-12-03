"""Sensitivity of the neighbour structure field (OOF RMSE over the prediction zone of all training wells) to its
bandwidth h, neighbour count k, anisotropy ratio and ridge lambda; one setting changed at a time.

    python -m analysis.field_sensitivity --out ../work/field_sensitivity.json
"""
import argparse, json, pickle, os, time
import numpy as np
from ssv.data import load_split, folds
from ssv.field import Field

DEFAULT = dict(h=900., k=128, lam=0.5, ratio=1.3)
GRID = [dict()] + [{"h": v} for v in (450., 1800.)] + [{"k": v} for v in (64, 256)] + \
       [{"ratio": v} for v in (1.0, 2.0)] + [{"lam": v} for v in (0.0, 2.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../work/field_sensitivity.json")
    ap.add_argument("--wells-cache", default="../results/train_wells.pkl")
    a = ap.parse_args()
    W = pickle.load(open(a.wells_cache, "rb")) if os.path.exists(a.wells_cache) else load_split("train")
    names = sorted(W); f = folds(names, 5, 42)
    res = []
    for g in GRID:
        c = dict(DEFAULT, **g); t0 = time.time(); se = n = 0.0; per = []
        for k in range(5):
            sup = [w for w, fk in zip(names, f) if fk != k]
            fld = Field(W, sup, ratio=c["ratio"])
            sk = nk = 0.0
            for w, fk in zip(names, f):
                if fk != k:
                    continue
                d = W[w]; K = d["K"]; y = d["TVT"][K:].astype(float); m = np.isfinite(y)
                pr = fld.path(d, h=c["h"], k=c["k"], lam=c["lam"], robust=0.05)[0]
                e = (pr - y)[m]; sk += (e ** 2).sum(); nk += m.sum()
            per.append(float(np.sqrt(sk / nk))); se += sk; n += nk
        r = dict(change=g or "default", rmse=float(np.sqrt(se / n)), folds=per, sec=round(time.time() - t0))
        print(json.dumps(r), flush=True); res.append(r)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
