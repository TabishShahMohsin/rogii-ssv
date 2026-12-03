"""Which GR(TVT) template matches the lateral GR best, and which separates the truth from the model's wrong path?

Templates (all as median smoothed GR in 1-ft TVT bins, bins sorted ascending):
  tw     the assigned typewell
  own    the well's own known section (TVT_input vs GR, rows 0..K-1)
  near   the 3 nearest other-fold wells, whole wells (build section + lateral), TVT shifted into the target's frame
         by c = S_t(K-1) - S_n(projection), S = TVT + Z
  own+near, all = tw+own+near   per-bin median of the available sources
Scores on the prediction zone: correlation and RMS of lateral GR vs template at the true TVT (where covered), and
for wells the model gets wrong by >10 ft: does the truth fit better than the model's path?

    python -m analysis.gr_templates
"""
import json, pickle
import numpy as np
from scipy.spatial import cKDTree
from ssv.data import split_names
from analysis.mispredictions import smooth, gr_reference

W = pickle.load(open("../results/train_wells.pkl", "rb"))
oof = {}
for f in range(5):
    oof.update(pickle.load(open(f"../work/oof/val_f{f}.pkl", "rb")))
PW = {r["well"]: r for r in json.load(open("../work/mispred/per_well.json"))}
names = sorted(W)
trees = {w: (cKDTree(np.c_[W[w]["X"][::5], W[w]["Y"][::5]]), np.arange(len(W[w]["X"]))[::5]) for w in names}
NK = 3


def full_tvt(d):
    return np.r_[d["TVT_input"][:d["K"]], d["TVT"][d["K"]:]].astype(float)


def binned(t, g):
    ok = np.isfinite(t) & np.isfinite(g)
    if ok.sum() < 5:
        return {}
    b = np.floor(t[ok]).astype(int)
    u, inv = np.unique(b, return_inverse=True)
    return {int(x): float(np.median(g[ok][inv == i])) for i, x in enumerate(u)}


def merge(dicts):
    keys = sorted(set().union(*[d.keys() for d in dicts]))
    return {k: float(np.median([d[k] for d in dicts if k in d])) for k in keys}


def lookup(tpl, path):
    """Template value at each path TVT where a filled bin lies within 1.5 ft (else nan)."""
    if not tpl:
        return np.full(len(path), np.nan)
    tt = np.array(sorted(tpl)) + 0.5                       # sorted bin centres
    tg = np.array([tpl[k] for k in sorted(tpl)])
    idx = np.clip(np.searchsorted(tt, path), 1, len(tt) - 1)
    near = np.minimum(np.abs(tt[idx] - path), np.abs(tt[idx - 1] - path)) < 1.5
    return np.where(near, np.interp(path, tt, tg), np.nan)


def gr_lateral(d):
    g = smooth(d["GR"])
    g[~np.isfinite(d["GR"])] = np.nan
    return g


def templates(w, tr):
    d = W[w]; K = d["K"]
    tt, tg = gr_reference(d)
    T = {"tw": binned(tt, smooth(tg)), "own": binned(d["TVT_input"][:K].astype(float), gr_lateral(d)[:K])}
    S0 = d["TVT_input"][K - 1] + d["Z"][K - 1]
    sub = np.c_[d["X"][K - 1::50], d["Y"][K - 1::50]]
    cand = sorted((float(np.median(trees[v][0].query(sub, k=1)[0])), v) for v in tr)[:NK]
    nears = []
    for dn, v in cand:
        n = W[v]
        _, i = trees[v][0].query([[d["X"][K - 1], d["Y"][K - 1]]], k=1)
        j = trees[v][1][int(i[0])]
        c = S0 - (full_tvt(n) + n["Z"])[j]
        nears.append(binned(full_tvt(n) + c, gr_lateral(n)))
    T["near"] = merge([x for x in nears if x])
    T["own+near"] = merge([x for x in (T["own"], T["near"]) if x])
    T["all"] = merge([x for x in (T["tw"], T["own"], T["near"]) if x])
    return T, [v for _, v in cand]


def score(g, ref):
    ok = np.isfinite(g) & np.isfinite(ref)
    if ok.sum() < 50:
        return np.nan, np.nan, float(ok.mean())
    return float(np.corrcoef(g[ok], ref[ok])[0, 1]), float(np.sqrt(np.mean((g[ok] - ref[ok]) ** 2))), float(ok.mean())


names_t = ["tw", "own", "near", "own+near", "all"]
rows = []
for fold in range(5):
    tr, va = split_names(W, fold)
    for w in va:
        d = W[w]; K = d["K"]
        y = d["TVT"][K:].astype(float); model = oof[w]["soft"]
        g = gr_lateral(d)[K:]
        T, nb = templates(w, tr)
        r = dict(well=w, rank=PW[w]["rank"], err=PW[w]["rmse_soft"], near_wells=nb)
        for k in names_t:
            rt, rm = lookup(T[k], np.where(np.isfinite(y), y, model)), lookup(T[k], model)
            c, rms, cov = score(g, rt)
            _, rms_m, cov_m = score(g, rm)
            both = np.isfinite(g) & np.isfinite(rt) & np.isfinite(rm)
            r[k] = dict(corr=c, rms=rms, cov=cov,
                        truth_better=(float(np.sqrt(np.mean((g - rt)[both] ** 2))) < float(np.sqrt(np.mean((g - rm)[both] ** 2))))
                        if both.sum() >= 50 else None)
        rows.append(r)
    print("fold", fold, flush=True)


def summ(sel, name):
    out = dict(group=name, wells=len(sel))
    for k in names_t:
        cs = [r[k]["corr"] for r in sel if np.isfinite(r[k]["corr"])]
        tb = [r[k]["truth_better"] for r in sel if r["err"] > 10 and r[k]["truth_better"] is not None]
        out[k] = dict(median_corr_at_truth=round(float(np.median(cs)), 3) if cs else None,
                      median_rms=round(float(np.nanmedian([r[k]["rms"] for r in sel])), 1),
                      median_coverage=round(float(np.median([r[k]["cov"] for r in sel])), 2),
                      wrong_wells_scored=len(tb),
                      truth_fits_better_in_wrong_wells=round(float(np.mean(tb)), 2) if tb else None)
    return out


S = [summ(rows, "all"), summ([r for r in rows if r["rank"] <= 50], "worst 50"),
     summ([r for r in rows if r["rank"] > 50], "rest")]
print(json.dumps(S, indent=1))
json.dump(dict(summary=S, rows=rows), open("../work/mispred/gr_templates.json", "w"), default=float)
