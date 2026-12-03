"""How many neighbour wells the structure field actually uses at each query point of the prediction zone.

The field fits a local dip from the k=128 nearest along-track dip observations (one every 20 ft on the support
wells), Gaussian-weighted with bandwidth h=900 ft in the anisotropic metric. Here: per query point, the number of
distinct wells among those 128 observations, the number of wells that carry >=5% of the weight, the effective
number of wells (1/sum of squared well weight shares) and the distance to the nearest observation.

    python -m recipe.neighbour_count [FOLD]
"""
import json, os, sys
import numpy as np
from ssv.data import split_names
from ssv.field import Field
from recipe.recipe import wells, OUT

fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0
W = wells()
tr, va = split_names(W, fold)
F = Field({w: W[w] for w in tr}, tr)
k, h = 128, 900.0
rows = []
for w in va:
    d = W[w]
    K, n = d["K"], len(d["MD"])
    q = np.arange(K, n, 200)                                  # a query point every 200 ft of MD
    xy = np.c_[d["X"][q], d["Y"][q]].astype(float)
    dd, ii = F.tree.query(F._m(xy), k=k)
    wid = F.O[ii, 5].astype(int)
    g = np.exp(-0.5 * (dd / h) ** 2)
    for j in range(len(q)):
        u, inv = np.unique(wid[j], return_inverse=True)
        sw = np.bincount(inv, weights=g[j])
        share = sw / max(sw.sum(), 1e-12)
        rows.append(dict(well=w, md_from_K=float(d["MD"][q[j]] - d["MD"][K - 1]), n_wells=len(u),
                         n_wells_5pct=int((share >= 0.05).sum()), n_eff=float(1 / (share ** 2).sum()),
                         d_near=float(dd[j, 0]), d_far=float(dd[j, -1]), wsum=float(g[j].sum())))
R = {k_: np.array([r[k_] for r in rows]) for k_ in rows[0] if k_ != "well"}
pct = lambda a: [round(float(np.percentile(a, p)), 1) for p in (10, 50, 90)]
summ = {k_: pct(R[k_]) for k_ in ("n_wells", "n_wells_5pct", "n_eff", "d_near", "d_far", "wsum")}
summ["share_points_single_well_5pct"] = round(float((R["n_wells_5pct"] <= 1).mean()), 3)
summ["share_points_no_obs_within_900ft"] = round(float((R["d_near"] > 900).mean()), 3)
summ["n_query_points"] = len(rows)
print(json.dumps(summ, indent=1))
json.dump(dict(summary=summ, rows=rows), open(os.path.join(OUT, f"neighbour_count_f{fold}.json"), "w"))
