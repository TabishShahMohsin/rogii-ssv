"""Neighbour-field RMSE on one fold as a function of k (observations used per query point) and bandwidth h.

    python -m recipe.field_k FOLD k1,k2,... [h1,h2,...]
"""
import json, os, sys, time
import numpy as np
from ssv.data import split_names
from ssv.field import Field
from recipe.recipe import wells, OUT

fold = int(sys.argv[1]); ks = [int(v) for v in sys.argv[2].split(",")]
hs = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [900.0]
W = wells()
tr, va = split_names(W, fold)
F = Field({w: W[w] for w in tr}, tr)
path = os.path.join(OUT, f"field_k_f{fold}.json")
res = json.load(open(path)) if os.path.exists(path) else {}
for k in ks:
    for h in hs:
        key = f"k{k}_h{int(h)}"
        if key in res:
            continue
        t0 = time.time(); se = n = 0.0
        for w in va:
            d = W[w]; y = d["TVT"][d["K"]:]
            p, _ = F.path(d, h=h, k=k, robust=0.05)
            m = np.isfinite(y); se += float(((p - y)[m] ** 2).sum()); n += m.sum()
        res[key] = round((se / n) ** 0.5, 3)
        print(key, res[key], f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(path, "w"))
print(res)
