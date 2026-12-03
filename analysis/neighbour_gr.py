"""Does a neighbour's own lateral GR (read against its interpreted TVT) separate the truth from the model's wrong
path where the typewell cannot?  Only neighbours that share the target's typewell (same TVT datum) are used.

Template of neighbour v: median lateral GR of v in 1-ft TVT bins over v's labelled lateral.
Misfit of a path t: RMS of (smoothed target GR - template(t)) over rows where the template exists.

    python -m analysis.neighbour_gr
"""
import glob, json, pickle
import numpy as np
from scipy.spatial import cKDTree
from ssv.data import split_names
from analysis.mispredictions import smooth, gr_reference

W = pickle.load(open("../results/train_wells.pkl", "rb"))
oof = {}
for p in glob.glob("../work/oof/val_f*.pkl"):
    oof.update(pickle.load(open(p, "rb")))
NN = json.load(open("../work/mispred/next_neighbours.json"))["per_well"]
rank = {r["well"]: r["rank"] for r in json.load(open("../work/mispred/per_well.json"))}
names = sorted(W)
TWS = {w: set(zip(np.round(W[w]["tw_TVT"], 2).tolist(), np.round(W[w]["tw_GR"], 2).tolist())) for w in names}


def same_datum(a, b):
    """Typewells share more than half of their (TVT, GR) samples: same typewell family, same TVT datum."""
    sa, sb = TWS[a], TWS[b]
    return len(sa & sb) > 0.5 * min(len(sa), len(sb))
trees = {w: cKDTree(np.c_[W[w]["X"][::5], W[w]["Y"][::5]]) for w in names}


def template(v):
    d = W[v]
    t = np.r_[d["TVT_input"][:d["K"]], d["TVT"][d["K"]:]].astype(float)
    g = smooth(d["GR"])
    ok = np.isfinite(t) & np.isfinite(d["GR"])
    b = np.floor(t[ok]).astype(int)
    u = np.unique(b)
    med = np.array([np.median(g[ok][b == x]) for x in u])
    return u.astype(float) + 0.5, med


def misfit_tpl(d, path, tpl, min_cov=0.3):
    K = d["K"]
    g = smooth(d["GR"])[K:]
    meas = np.isfinite(d["GR"][K:])
    tt, tg = tpl
    inside = (path >= tt[0]) & (path <= tt[-1])
    # bins must be dense: nearest template bin within 1.5 ft
    idx = np.clip(np.searchsorted(tt, path), 1, len(tt) - 1)
    near = np.minimum(np.abs(tt[idx] - path), np.abs(tt[idx - 1] - path)) < 1.5
    use = meas & inside & near
    if use.mean() < min_cov * max(meas.mean(), 1e-9):
        return np.nan, float(use.mean())
    ref = np.interp(path, tt, tg)
    return float(np.sqrt(np.mean((g[use] - ref[use]) ** 2))), float(use.mean())


def misfit_tw(d, path):
    K = d["K"]
    g = smooth(d["GR"])[K:]
    meas = np.isfinite(d["GR"][K:])
    tt, tg = gr_reference(d)
    ref = smooth(np.interp(path, tt, tg))
    return float(np.sqrt(np.mean((g[meas] - ref[meas]) ** 2)))


rows = []
for fold in range(5):
    tr, va = split_names(W, fold)
    trs = [v for v in tr]
    for w in va:
        d = W[w]; K = d["K"]; y = d["TVT"][K:]; m = np.isfinite(y)
        if m.sum() < 100:
            continue
        sub = np.c_[d["X"][K - 1::50], d["Y"][K - 1::50]]
        same = [v for v in trs if same_datum(v, w)]
        if not same:
            rows.append(dict(well=w, rank=rank[w], has_nbr=False)); continue
        dist = sorted((float(np.median(trees[v].query(sub, k=1)[0])), v) for v in same)
        dn, v = dist[0]
        tpl = template(v)
        soft = np.where(m, oof[w]["soft"], np.nan)
        truth = np.where(m, y, oof[w]["soft"])
        mt_t, cov_t = misfit_tpl(d, truth, tpl)
        mt_m, cov_m = misfit_tpl(d, oof[w]["soft"], tpl)
        rows.append(dict(well=w, rank=rank[w], has_nbr=True, nbr=v, nbr_dist=dn,
                         nbr_tpl_truth=mt_t, nbr_tpl_model=mt_m, cov_truth=cov_t, cov_model=cov_m,
                         tw_truth=misfit_tw(d, truth), tw_model=misfit_tw(d, oof[w]["soft"]),
                         err_model=float(np.sqrt(np.mean(((oof[w]["soft"] - y)[m]) ** 2)))))
    print("fold", fold, flush=True)


def stats(sel, name):
    s = [r for r in sel if r.get("has_nbr") and np.isfinite(r["nbr_tpl_truth"]) and np.isfinite(r["nbr_tpl_model"])]
    big = [r for r in s if r["err_model"] > 10]
    f = lambda L, a, b: round(float(np.mean([r[a] < r[b] for r in L])), 2) if L else None
    return dict(group=name, wells=len(sel), with_same_family_nbr=sum(r.get("has_nbr", False) for r in sel),
                usable=len(s), median_nbr_dist=round(float(np.median([r["nbr_dist"] for r in s])), 0) if s else None,
                truth_fits_better_typewell=f(s, "tw_truth", "tw_model"),
                truth_fits_better_nbr_template=f(s, "nbr_tpl_truth", "nbr_tpl_model"),
                wells_model_err_gt10=len(big),
                err_gt10_truth_better_typewell=f(big, "tw_truth", "tw_model"),
                err_gt10_truth_better_nbr=f(big, "nbr_tpl_truth", "nbr_tpl_model"),
                median_tw_misfit_truth=round(float(np.median([r["tw_truth"] for r in s])), 1) if s else None,
                median_nbr_misfit_truth=round(float(np.median([r["nbr_tpl_truth"] for r in s])), 1) if s else None)

S = [stats(rows, "all"), stats([r for r in rows if r["rank"] <= 50], "worst 50"),
     stats([r for r in rows if r["rank"] <= 20], "worst 20"), stats([r for r in rows if r["rank"] > 50], "rest")]
print(json.dumps(S, indent=1))
json.dump(dict(summary=S, rows=rows), open("../work/mispred/neighbour_gr.json", "w"), default=float)
for r in sorted([r for r in rows if r["rank"] <= 20], key=lambda r: r["rank"]):
    if r.get("has_nbr"):
        print(f"#{r['rank']:2d} {r['well']} err {r['err_model']:5.1f} nbr {r['nbr']} {r['nbr_dist']:6.0f} ft | typewell truth/model "
              f"{r['tw_truth']:5.1f}/{r['tw_model']:5.1f} | nbr template truth/model {r['nbr_tpl_truth']:5.1f}/{r['nbr_tpl_model']:5.1f}")
    else:
        print(f"#{r['rank']:2d} {r['well']} no same-typewell neighbour in other folds")
