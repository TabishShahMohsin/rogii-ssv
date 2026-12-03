"""Row-by-row check: beside the nearest neighbour, does the target's GR look like the neighbour's GR where both
wells are on the same rock?

For each prediction-zone row i of the target: project onto the neighbour's nearest trajectory point j (only if
closer than MAXD ft). The neighbour logs rock at TVT_n(j); shifted into the target frame, tau_j = TVT_n(j) + c with
c = S_t(K-1) - S_n(proj(K-1)), S = TVT + Z (same anchor shift as the neighbour-as-prediction paths).
Same rock where |TVT_truth(i) - tau_j| is small: there GR_t(i) and GR_n(j) should agree if the neighbour's GR is a
usable local template. Compared with the typewell read at the true TVT.

    python -m analysis.neighbour_gr_local well1 well2 ...   (default: a few worst and a few good wells)
"""
import json, pickle, sys
import numpy as np
from scipy.spatial import cKDTree
from ssv.data import split_names
from analysis.mispredictions import smooth, gr_reference

MAXD, SAME = 300.0, 2.0
W = pickle.load(open("../results/train_wells.pkl", "rb"))
oof = {}
for f in range(5):
    oof.update(pickle.load(open(f"../work/oof/val_f{f}.pkl", "rb")))
NN = json.load(open("../work/mispred/next_neighbours.json"))["per_well"]
PW = {r["well"]: r for r in json.load(open("../work/mispred/per_well.json"))}
fold_of = {}
for f in range(5):
    for w in split_names(W, f)[1]:
        fold_of[w] = f


def full_tvt(d):
    return np.r_[d["TVT_input"][:d["K"]], d["TVT"][d["K"]:]].astype(float)


def nearest_other_fold(w):
    d = W[w]; K = d["K"]
    tr = split_names(W, fold_of[w])[0]
    sub = np.c_[d["X"][K - 1::50], d["Y"][K - 1::50]]
    best = None
    for v in tr:
        t = cKDTree(np.c_[W[v]["X"][::5], W[v]["Y"][::5]])
        dm = float(np.median(t.query(sub, k=1)[0]))
        if best is None or dm < best[0]:
            best = (dm, v)
    return best


def lateral_rows(n, max_slope=0.15, win=50):
    """Rows of the near-horizontal part of a well (|dZ/dMD| < max_slope over win rows): only there does the
    neighbour log the same rock interval the target drills through."""
    md, z = n["MD"].astype(float), n["Z"].astype(float)
    i = np.arange(len(md)); a = np.clip(i - win, 0, len(md) - 1); b = np.clip(i + win, 0, len(md) - 1)
    slope = np.abs(z[b] - z[a]) / np.maximum(md[b] - md[a], 1e-6)
    return np.flatnonzero(slope < max_slope)


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 30 else np.nan


def analyse(w):
    d = W[w]; K = d["K"]
    dm, v = nearest_other_fold(w)
    n = W[v]
    lat = lateral_rows(n)
    tree = cKDTree(np.c_[n["X"][lat], n["Y"][lat]])
    xy = np.c_[d["X"][K - 1:], d["Y"][K - 1:]]
    dd, jj = tree.query(xy, k=1)
    jj = lat[jj]
    Sn = full_tvt(n) + n["Z"]
    c = (d["TVT_input"][K - 1] + d["Z"][K - 1]) - Sn[jj[0]]
    tau = full_tvt(n)[jj[1:]] + c                         # neighbour's rock, in the target's TVT frame
    dd = dd[1:]; jj = jj[1:]
    y = d["TVT"][K:].astype(float)
    model = oof[w]["soft"]
    gt = smooth(d["GR"])[K:]
    gt[~np.isfinite(d["GR"][K:])] = np.nan
    gn = smooth(n["GR"])[jj]
    gn[~np.isfinite(n["GR"][jj])] = np.nan
    tt, tg = gr_reference(d)
    tw_truth = np.interp(y, tt, tg)                          # tt sorted in gr_reference
    tw_model = np.interp(model, tt, tg)
    close = dd < MAXD
    same_truth = close & (np.abs(y - tau) < SAME)
    same_model = close & (np.abs(model - tau) < SAME)
    r = dict(well=w, rank=PW[w]["rank"], err_model=PW[w]["rmse_soft"], nbr=v, nbr_median_dist=round(dm),
             rows_close=int(close.sum()), share_close=round(float(close.mean()), 2),
             truth_on_nbr_rock=int(same_truth.sum()), model_on_nbr_rock=int(same_model.sum()),
             corr_gr_nbr_where_truth_same_rock=corr(gt[same_truth], gn[same_truth]),
             corr_gr_nbr_where_model_same_rock=corr(gt[same_model], gn[same_model]),
             corr_gr_nbr_all_close=corr(gt[close], gn[close]),
             corr_gr_typewell_at_truth=corr(gt, tw_truth), corr_gr_typewell_at_model=corr(gt, tw_model),
             rms_gr_nbr_truth_same=float(np.sqrt(np.nanmean((gt - gn)[same_truth] ** 2))) if same_truth.sum() else np.nan,
             rms_gr_tw_truth=float(np.sqrt(np.nanmean((gt - tw_truth) ** 2))),
             rmse_tau_vs_truth_close=float(np.sqrt(np.nanmean((tau - y)[close] ** 2))) if close.sum() else np.nan)
    return r, dict(md=d["MD"][K:], y=y, model=model, tau=tau, close=close, gt=gt, gn=gn, tw_truth=tw_truth,
                   tw_model=tw_model, dist=dd)


def plot(results, series, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(results)
    fig, ax = plt.subplots(2 * k, 1, figsize=(13, 3.0 * k), sharex=False)
    for i, (r, s) in enumerate(zip(results, series)):
        a, b = ax[2 * i], ax[2 * i + 1]
        md = s["md"]
        a.plot(md, s["y"], "k", lw=1.3, label="truth")
        a.plot(md, s["model"], "tab:blue", lw=1, label="model")
        a.plot(md, np.where(s["close"], s["tau"], np.nan), "tab:orange", lw=1, label=f"neighbour rock, shifted (<{MAXD:.0f} ft)")
        a.plot(md, np.where(~s["close"], s["tau"], np.nan), color="tab:orange", lw=0.5, alpha=0.4)
        a.invert_yaxis(); a.set_ylabel("TVT", fontsize=7)
        lo = np.nanmin([s["y"].min(), s["model"].min()]) - 10; hi = np.nanmax([s["y"].max(), s["model"].max()]) + 10
        a.set_ylim(hi, lo)
        a.set_title(f"#{r['rank']} {r['well']} (model {r['err_model']:.1f} ft) vs neighbour {r['nbr']} "
                    f"(median {r['nbr_median_dist']} ft): corr GR target-vs-neighbour where truth is on the neighbour's "
                    f"rock {r['corr_gr_nbr_where_truth_same_rock']:.2f} ({r['truth_on_nbr_rock']} rows); "
                    f"typewell at truth {r['corr_gr_typewell_at_truth']:.2f}", fontsize=8)
        if i == 0:
            a.legend(fontsize=6, ncol=3)
        b.plot(md, s["gt"], "k", lw=0.8, label="target GR")
        b.plot(md, np.where(s["close"], s["gn"], np.nan), "tab:orange", lw=0.8, label="neighbour GR at projected point")
        b.plot(md, s["tw_truth"], "tab:green", lw=0.7, alpha=0.8, label="typewell at true TVT")
        b.plot(md, s["tw_model"], "tab:blue", lw=0.6, alpha=0.6, label="typewell at model TVT")
        b.set_ylabel("GR", fontsize=7)
        same = np.abs(s["y"] - s["tau"]) < SAME
        for x0 in md[s["close"] & same][::20]:
            b.axvline(x0, color="tab:orange", alpha=0.08, lw=3)
        if i == 0:
            b.legend(fontsize=6, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    wells = sys.argv[1:]
    if not wells:
        worst = [r["well"] for r in sorted(PW.values(), key=lambda r: r["rank"]) if r["rank"] <= 30
                 and NN[r["well"]]["dist"][0] < 450][:5]
        good = [r["well"] for r in sorted(PW.values(), key=lambda r: r["rank"]) if r["rank"] > 300
                and NN[r["well"]]["dist"][0] < 300][:3]
        wells = worst + good
    out, ser = [], []
    for w in wells:
        r, s = analyse(w)
        out.append(r); ser.append(s)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
    json.dump(out, open("../work/mispred/neighbour_gr_local.json", "w"), default=float, indent=1)
    plot(out, ser, "../work/mispred/neighbour_gr_local.png")
