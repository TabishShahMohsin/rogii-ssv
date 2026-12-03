"""How do the interpreter's paths differ in style from the model's? Statistics of the structural surface
S = TVT + Z along the prediction zone, sampled every 80 ft of MD (the lattice chunk), for truth, soft and hard paths.

  move sd        sd of the 80-ft moves m_k (how steep / variable the dips are)
  dmove sd       sd of m_k - m_{k-1}  (kinks: smoothness)
  kinks/kft      changes of move > 1 ft per 80 ft, per 1000 ft
  lag-1 ac       autocorrelation of the moves (momentum)
  first move     |m_0 - move of the known section just before K| (continuity at the hand-over)
  net dip        (S_end - S_K) / length, ft/kft

    python -m analysis.path_style
"""
import json, pickle
import numpy as np

D = 80
W = pickle.load(open("../results/train_wells.pkl", "rb"))
oof = {}
for f in range(5):
    oof.update(pickle.load(open(f"../work/oof/val_f{f}.pkl", "rb")))
PW = {r["well"]: r for r in json.load(open("../work/mispred/per_well.json"))}


def stats(md, S, known_move):
    grid = np.arange(md[0], md[-1], D)
    s = np.interp(grid, md, S)                     # md increasing
    m = np.diff(s)
    if len(m) < 6:
        return None
    dm = np.diff(m)
    ac = float(np.corrcoef(m[:-1], m[1:])[0, 1]) if m.std() > 1e-6 else np.nan
    return dict(move_sd=float(m.std()), dmove_sd=float(dm.std()),
                kinks_per_kft=float((np.abs(dm) > 1.0).sum() / (len(m) * D / 1000)),
                lag1_ac=ac, first_move_jump=float(abs(m[0] - known_move)),
                net_dip=float((s[-1] - s[0]) / (len(m) * D / 1000)))


rows = []
for w, pr in oof.items():
    d = W[w]; K = d["K"]
    md = d["MD"][K - 1:].astype(float); z = d["Z"][K - 1:].astype(float)
    y = d["TVT"][K:].astype(float)
    if not np.isfinite(y).all():
        y = np.where(np.isfinite(y), y, pr["soft"])
    t0 = d["TVT_input"][K - 1]
    # move of the known section over the last 80 ft
    j = np.searchsorted(d["MD"], d["MD"][K - 1] - D)
    Sk = d["TVT_input"][:K] + d["Z"][:K]
    known_move = float(Sk[K - 1] - Sk[j])
    r = dict(well=w, rank=PW[w]["rank"])
    for k, t in (("truth", y), ("soft", pr["soft"]), ("hard", pr["hard"])):
        S = np.r_[t0, t] + z
        r[k] = stats(md, S, known_move)
    if all(r[k] for k in ("truth", "soft", "hard")):
        rows.append(r)

keys = ["move_sd", "dmove_sd", "kinks_per_kft", "lag1_ac", "first_move_jump", "net_dip"]


def summ(sel, name):
    out = dict(group=name, wells=len(sel))
    for k in keys:
        out[k] = {p: round(float(np.nanmedian([r[p][k] for r in sel])), 3) for p in ("truth", "soft", "hard")}
    # per-well: does the model's net dip differ from the truth's by more than 2 ft/kft
    out["net_dip_abs_diff_soft"] = round(float(np.median([abs(r["soft"]["net_dip"] - r["truth"]["net_dip"]) for r in sel])), 2)
    return out


S = [summ(rows, "all"), summ([r for r in rows if r["rank"] <= 50], "worst 50"), summ([r for r in rows if r["rank"] > 50], "rest")]
for s in S:
    print(f"== {s['group']} ({s['wells']} wells)   median per well:  truth / soft / hard")
    for k in keys:
        v = s[k]; print(f"   {k:16s} {v['truth']:8.3f} {v['soft']:8.3f} {v['hard']:8.3f}")
    print(f"   |net dip soft - truth| median {s['net_dip_abs_diff_soft']} ft/kft")
json.dump(dict(summary=S, rows=rows), open("../work/mispred/path_style.json", "w"), default=float)
