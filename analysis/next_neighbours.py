"""Do the 1st..5th nearest neighbour wells carry the right structure where the model fails?

Each neighbour gives a 'surface' prediction: S = TVT + Z read on the neighbour at the projection of every
prediction-zone point (nearest trajectory point), shifted so it matches the target's known S at the last known row
(levels do not transfer, shapes do), then TVT = S - Z. Neighbours are other-fold wells ranked by the median
distance from the target's prediction zone. Selection by GR misfit uses only test-time information.

    python -m analysis.next_neighbours
"""
import glob, json, pickle
import numpy as np
from scipy.spatial import cKDTree
from ssv.data import split_names
from analysis.mispredictions import gr_misfit

W = pickle.load(open("../results/train_wells.pkl", "rb"))
oof = {}
for p in glob.glob("../work/oof/val_f*.pkl"):
    oof.update(pickle.load(open(p, "rb")))
NB = pickle.load(open("../work/mispred/nb_train.pkl", "rb"))
rank = {r["well"]: r["rank"] for r in json.load(open("../work/mispred/per_well.json"))}
names = sorted(W)
trees = {w: (cKDTree(np.c_[W[w]["X"][::5], W[w]["Y"][::5]]), np.arange(len(W[w]["X"]))[::5]) for w in names}
NK = 5
res = {}
for fold in range(5):
    tr, va = split_names(W, fold)
    for w in va:
        d = W[w]; K = d["K"]; y = d["TVT"][K:]; m = np.isfinite(y)
        xy = np.c_[d["X"][K - 1:], d["Y"][K - 1:]]
        sub = xy[::50]
        cand = []
        for v in tr:
            dist = trees[v][0].query(sub, k=1)[0]
            cand.append((np.median(dist), v))
        cand.sort()
        preds, dists = [], []
        for dmed, v in cand[:NK]:
            dd, ii = trees[v][0].query(xy, k=1)
            rows = trees[v][1][ii]
            Sv = (W[v]["TVT"] + W[v]["Z"])[rows]
            Sv = np.where(np.isfinite(Sv), Sv, np.nan)
            S0 = d["TVT_input"][K - 1] + d["Z"][K - 1]
            S = Sv - Sv[0] + S0
            t = S[1:] - d["Z"][K:]
            t = np.where(np.isfinite(t), t, oof[w]["soft"])
            preds.append(t); dists.append(float(dmed))
        e = lambda t: float(((t - y)[m] ** 2).sum())
        r = dict(n=int(m.sum()), model=e(oof[w]["soft"]), field=e(NB[w]["path"]),
                 nbr=[e(t) for t in preds], dist=dists, rank=rank[w])
        grs = [gr_misfit(d, oof[w]["soft"])] + [gr_misfit(d, t) for t in preds]
        allp = [oof[w]["soft"]] + preds
        r["gr_pick"] = e(allp[int(np.nanargmin(grs))])
        r["gr_pick_idx"] = int(np.nanargmin(grs))
        res[w] = r
    print("fold", fold, flush=True)

def pooled(sel, key):
    se = sum(key(res[w]) for w in sel); n = sum(res[w]["n"] for w in sel)
    return round(float(np.sqrt(se / n)), 2)

worst = [w for w in res if res[w]["rank"] <= 50]
rest = [w for w in res if res[w]["rank"] > 50]
out = {}
for name, sel in (("all", list(res)), ("worst50", worst), ("rest", rest)):
    o = dict(model=pooled(sel, lambda r: r["model"]), field=pooled(sel, lambda r: r["field"]))
    for k in range(NK):
        o[f"nbr{k+1}"] = pooled(sel, lambda r, k=k: r["nbr"][k])
    o["oracle_best_of_5_nbrs"] = pooled(sel, lambda r: min(r["nbr"]))
    o["oracle_model_or_nbr1"] = pooled(sel, lambda r: min(r["model"], r["nbr"][0]))
    o["oracle_model_or_nbr1or2"] = pooled(sel, lambda r: min(r["model"], *r["nbr"][:2]))
    o["oracle_model_or_any5"] = pooled(sel, lambda r: min(r["model"], *r["nbr"]))
    o["gr_pick_model_or_5nbrs"] = pooled(sel, lambda r: r["gr_pick"])
    o["share_wells_some_nbr_beats_model"] = round(float(np.mean([min(res[w]["nbr"]) < res[w]["model"] for w in sel])), 2)
    o["share_wells_nbr2_beats_nbr1"] = round(float(np.mean([res[w]["nbr"][1] < res[w]["nbr"][0] for w in sel])), 2)
    o["median_dist_nbr1_ft"] = round(float(np.median([res[w]["dist"][0] for w in sel])))
    o["median_dist_nbr2_ft"] = round(float(np.median([res[w]["dist"][1] for w in sel])))
    out[name] = o
print(json.dumps(out, indent=1))
json.dump(dict(summary=out, per_well=res), open("../work/mispred/next_neighbours.json", "w"))
for w in sorted(worst, key=lambda w: res[w]["rank"])[:20]:
    r = res[w]
    rm = lambda s: (s / r["n"]) ** 0.5
    print(f"#{r['rank']:2d} {w} model {rm(r['model']):5.1f} field {rm(r['field']):5.1f} nbrs " +
          " ".join(f"{rm(x):5.1f}" for x in r["nbr"]) + f"  dist {r['dist'][0]:.0f}/{r['dist'][1]:.0f}  GRpick {r['gr_pick_idx']} -> {rm(r['gr_pick']):.1f}")
