"""Neighbour GR as a template after shifting the neighbour's TVT into the target's frame.

Shift: c = S_target(last known row) - S_nbr(projection of that point onto the neighbour), S = TVT + Z.
If layers are parallel between the wells, the rock the neighbour logs at TVT_n sits at TVT_n + c in the target's frame.
Template: neighbour GR binned (1 ft) on TVT_n + c, sorted. Misfit of a path t: RMS(target GR - template(t)) where
the template has data (within 1.5 ft of a filled bin). Works across typewell families (no datum assumption).

    python -m analysis.neighbour_gr_shift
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
NB = pickle.load(open("../work/mispred/nb_train.pkl", "rb"))
rank = {r["well"]: r["rank"] for r in json.load(open("../work/mispred/per_well.json"))}
names = sorted(W)
trees = {w: (cKDTree(np.c_[W[w]["X"][::5], W[w]["Y"][::5]]), np.arange(len(W[w]["X"]))[::5]) for w in names}
NK = 3


NORM = __import__("os").environ.get("GRNORM", "0") == "1"


def norm(g, ref):
    """Per-well GR calibration: (g - median) / robust sd, statistics from that well's own log (ref)."""
    if not NORM:
        return g
    r = ref[np.isfinite(ref)]
    med = np.median(r); mad = 1.4826 * np.median(np.abs(r - med)) + 1e-6
    return (g - med) / mad


def full_tvt(d):
    return np.r_[d["TVT_input"][:d["K"]], d["TVT"][d["K"]:]].astype(float)


def template(v, c):
    d = W[v]
    t = full_tvt(d) + c
    g = norm(smooth(d["GR"]), d["GR"])
    ok = np.isfinite(t) & np.isfinite(d["GR"])
    b = np.floor(t[ok]).astype(int)
    u, inv = np.unique(b, return_inverse=True)                 # np.unique returns sorted bins
    med = np.array([np.median(g[ok][inv == i]) for i in range(len(u))])
    return u.astype(float) + 0.5, med


def misfit(g, meas, path, tpl):
    tt, tg = tpl                                                # tt sorted ascending
    idx = np.clip(np.searchsorted(tt, path), 1, len(tt) - 1)
    near = np.minimum(np.abs(tt[idx] - path), np.abs(tt[idx - 1] - path)) < 1.5
    use = meas & near
    if use.sum() < 0.3 * meas.sum() or use.sum() < 50:
        return np.nan
    ref = np.interp(path, tt, tg)
    return float(np.sqrt(np.mean((g[use] - ref[use]) ** 2)))


def misfit_tw(d, g, meas, path):
    tt, tg = gr_reference(d)                                    # sorted inside gr_reference
    ref = np.interp(path, tt, norm(tg, tg))
    return float(np.sqrt(np.mean((g[meas] - ref[meas]) ** 2)))


rows = []
for fold in range(5):
    tr, va = split_names(W, fold)
    for w in va:
        d = W[w]; K = d["K"]; y = d["TVT"][K:].astype(float); m = np.isfinite(y)
        g = norm(smooth(d["GR"]), d["GR"])[K:]
        meas = np.isfinite(d["GR"][K:])
        xy = np.c_[d["X"][K - 1:], d["Y"][K - 1:]]
        sub = xy[::50]
        cand = sorted((float(np.median(trees[v][0].query(sub, k=1)[0])), v) for v in tr)[:NK]
        S0 = d["TVT_input"][K - 1] + d["Z"][K - 1]
        paths, tpls, dists = [], [], []
        for dn, v in cand:
            dd, ii = trees[v][0].query(xy, k=1)
            rws = trees[v][1][ii]
            Sv = (full_tvt(W[v]) + W[v]["Z"])[rws]
            c = S0 - Sv[0]
            t = Sv[1:] + c - d["Z"][K:]
            paths.append(np.where(np.isfinite(t), t, oof[w]["soft"]))
            tpls.append(template(v, c - (W[v]["Z"][rws[0]] - d["Z"][K - 1]) * 0 + 0.0))
            dists.append(dn)
        truth = np.where(m, y, oof[w]["soft"])
        model = oof[w]["soft"]
        e = lambda t: float(((t - y)[m] ** 2).sum())
        r = dict(well=w, rank=rank[w], n=int(m.sum()), dist=dists,
                 err_model=float(np.sqrt(e(model) / m.sum())),
                 tw_truth=misfit_tw(d, g, meas, truth), tw_model=misfit_tw(d, g, meas, model),
                 nb_truth=misfit(g, meas, truth, tpls[0]), nb_model=misfit(g, meas, model, tpls[0]),
                 se=dict(model=e(model), field=e(NB[w]["path"]), **{f"nbr{k+1}": e(p) for k, p in enumerate(paths)}))
        # selection among model / shifted-neighbour paths by GR misfit (test-time information only)
        C = [("model", model)] + [(f"nbr{k+1}", p) for k, p in enumerate(paths)]
        sc_tw = [misfit_tw(d, g, meas, p) for _, p in C]
        sc_nb = [np.nanmean([misfit(g, meas, p, T) for j, T in enumerate(tpls) if j != i - 1] or [np.nan])
                 for i, (_, p) in enumerate(C)]
        r["pick_tw"] = C[int(np.argmin(sc_tw))][0]
        sc_comb = [a + (b if np.isfinite(b) else a) for a, b in zip(sc_tw, sc_nb)]
        r["pick_comb"] = C[int(np.argmin(sc_comb))][0]
        okn = [i for i, s in enumerate(sc_nb) if np.isfinite(s)]
        r["pick_nb"] = C[okn[int(np.argmin([sc_nb[i] for i in okn]))]][0] if okn else "model"
        rows.append(r)
    print("fold", fold, flush=True)


def summ(sel, name):
    n = sum(r["n"] for r in sel)
    pooled = lambda f: round(float(np.sqrt(sum(f(r) for r in sel) / n)), 2)
    big = [r for r in sel if r["err_model"] > 10]
    ok = [r for r in big if np.isfinite(r["nb_truth"]) and np.isfinite(r["nb_model"])]
    return dict(group=name, wells=len(sel), model=pooled(lambda r: r["se"]["model"]),
                pick_by_typewell=pooled(lambda r: r["se"][r["pick_tw"]]),
                pick_by_shifted_nbr_gr=pooled(lambda r: r["se"][r["pick_nb"]]),
                pick_by_both=pooled(lambda r: r["se"][r["pick_comb"]]),
                hindsight_best=pooled(lambda r: min(r["se"]["model"], *[r["se"][f"nbr{k+1}"] for k in range(NK)])),
                err_gt10=len(big), err_gt10_scorable_with_nbr=len(ok),
                truth_better_typewell=round(float(np.mean([r["tw_truth"] < r["tw_model"] for r in ok])), 2) if ok else None,
                truth_better_shifted_nbr=round(float(np.mean([r["nb_truth"] < r["nb_model"] for r in ok])), 2) if ok else None,
                median_misfit_truth_typewell=round(float(np.median([r["tw_truth"] for r in sel])), 1),
                median_misfit_truth_shifted_nbr=round(float(np.nanmedian([r["nb_truth"] for r in sel])), 1))

S = [summ(rows, "all"), summ([r for r in rows if r["rank"] <= 50], "worst 50"), summ([r for r in rows if r["rank"] > 50], "rest")]
print(json.dumps(S, indent=1))
json.dump(dict(summary=S, rows=rows), open("../work/mispred/neighbour_gr_shift%s.json" % ("_norm" if NORM else ""), "w"), default=float)
for r in sorted([r for r in rows if r["rank"] <= 20], key=lambda r: r["rank"]):
    rm = lambda k: (r["se"][k] / r["n"]) ** 0.5
    print(f"#{r['rank']:2d} {r['well']} model {rm('model'):5.1f} nbr1-3 {rm('nbr1'):5.1f} {rm('nbr2'):5.1f} {rm('nbr3'):5.1f}"
          f" | tw truth/model {r['tw_truth']:5.1f}/{r['tw_model']:5.1f} | shifted-nbr truth/model {r['nb_truth']:5.1f}/{r['nb_model']:5.1f}"
          f" | picks tw:{r['pick_tw']} nb:{r['pick_nb']} both:{r['pick_comb']}")
