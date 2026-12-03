"""Hand-crafted-cost decoder (untrained net = clipped squared GR misfit, zero transitions) on all wells of one
validation fold, in slices (for machines that limit run time). Accumulates per-well squared errors in a JSON.

    python -m recipe.hand_eval FOLD START STOP
"""
import json, os, sys, torch, numpy as np
from ssv.config import Config
from ssv.data import split_names
from ssv.features import prep, to_torch, gr_stats, Lattice
from ssv.model import SSVNet, fit_stats, decode
from ssv import neighbours
from recipe.recipe import wells, OUT

fold, a, b = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
cfg = Config(fold=fold)
W = wells()
tr, va = split_names(W, fold, cfg.n_folds, cfg.fold_seed)
NB = neighbours.train_cache(W, os.path.join(OUT, "nb_train.pkl"), cfg.n_folds, cfg.fold_seed)
gmu, gsd = gr_stats({w: W[w] for w in tr})
lat = Lattice(cfg, "cpu")
rs = np.random.RandomState(0)
sub = list(rs.choice(tr, 40, replace=False))
stats = fit_stats([to_torch(prep(w, W[w], NB[w], cfg, gmu, gsd), "cpu") for w in sub], lat, cfg)
net = SSVNet(cfg, stats).eval()
path = os.path.join(OUT, f"hand_f{fold}.json")
res = json.load(open(path)) if os.path.exists(path) else {}
with torch.no_grad():
    for w in va[a:b]:
        if w in res:
            continue
        p = to_torch(prep(w, W[w], NB[w], cfg, gmu, gsd), "cpu")
        out = {}
        for k, hard in (("soft", False), ("hard", True)):
            t = decode(net, [p], lat, hard)[0]
            out[k] = float(((t - p["y"]) ** 2 * p["lm"]).sum())
        out["n"] = float(p["lm"].sum())
        res[w] = out
json.dump(res, open(path, "w"))
n = sum(v["n"] for v in res.values())
print(len(res), "of", len(va), {k: round((sum(v[k] for v in res.values()) / n) ** 0.5, 3) for k in ("soft", "hard")})
