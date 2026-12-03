"""Where and why the final model is wrong: per-well anatomy of the out-of-fold predictions.

For every well: RMSE of the model (soft / hard), of the neighbour field and of holding the last TVT; the split of
the squared error into a constant offset, a linear drift along MD and a residual; the MD (from the last known row)
at which the error first exceeds 5 ft and stays above it; and the GR misfit (lateral GR vs typewell GR read at
the TVT) along the truth and along the prediction. A prediction that fits the GR as well as the truth while being
wrong is a GR alias: the GR cannot tell them apart.

    python -m analysis.mispredictions --oof ../work/oof/val_f*.pkl --out ../work/mispred
"""
import argparse
import glob
import json
import os
import pickle
import numpy as np
from ssv.data import load_split
from ssv import neighbours


def gr_reference(d):
    t, g = d["tw_TVT"].astype(float), d["tw_GR"].astype(float)
    m = np.isfinite(t) & np.isfinite(g)
    o = np.argsort(t[m])
    return t[m][o], g[m][o]


def smooth(x, k=9):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    xi = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    return np.convolve(xi, np.ones(k) / k, mode="same")


def gr_misfit(d, tvt):
    """RMS of (lateral GR - typewell GR at tvt) over prediction-zone rows with measured GR (both 9-row smoothed)."""
    K = d["K"]
    g = d["GR"][K:].astype(float)
    ok = np.isfinite(g)
    tt, tg = gr_reference(d)
    ref = np.interp(tvt, tt, tg)
    gs = smooth(d["GR"])[K:]
    return float(np.sqrt(np.mean((gs[ok] - smooth(ref)[ok]) ** 2))) if ok.sum() > 10 else np.nan


def decompose(md, e):
    """Squared error split into constant offset, linear drift and residual."""
    x = md - md[0]
    A = np.c_[np.ones_like(x), x]
    c0 = e.mean()
    coef = np.linalg.lstsq(A, e, rcond=None)[0]
    lin = A @ coef
    tot = (e ** 2).sum()
    return dict(offset=float(len(e) * c0 ** 2 / tot), drift=float(((lin - c0) ** 2).sum() / tot),
                resid=float(((e - lin) ** 2).sum() / tot), slope_ft_per_kft=float(coef[1] * 1000), mean_err=float(c0))


def onset(md, e, thr=5.0):
    """MD from the last known row at which |error| exceeds thr and stays above it for 500 ft (nan if never)."""
    bad = np.abs(e) > thr
    for i in np.flatnonzero(bad):
        j = np.searchsorted(md, md[i] + 500)
        if bad[i:j].mean() > 0.9:
            return float(md[i] - md[0])
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True)
    ap.add_argument("--out", default="../work/mispred")
    ap.add_argument("--wells-cache", default="../results/train_wells.pkl")
    ap.add_argument("--plots", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W = pickle.load(open(a.wells_cache, "rb")) if os.path.exists(a.wells_cache) else load_split("train")
    oof = {}
    for p in sorted(p for g in a.oof for p in glob.glob(g)):
        oof.update(pickle.load(open(p, "rb")))
    NB = neighbours.train_cache(W, os.path.join(a.out, "nb_train.pkl"))
    rows = []
    for w, pr in oof.items():
        d = W[w]
        K = d["K"]
        y = d["TVT"][K:].astype(float)
        md = d["MD"][K:].astype(float)
        m = np.isfinite(y)
        soft, hard, fld = pr["soft"], pr["hard"], NB[w]["path"].astype(float)
        hold = np.full(len(y), d["TVT_input"][K - 1])
        e = (soft - y)[m]
        r = dict(well=w, n=int(m.sum()), length_ft=float(md[-1] - md[0]),
                 se_soft=float((e ** 2).sum()), rmse_soft=float(np.sqrt(np.mean(e ** 2))),
                 rmse_hard=float(np.sqrt(np.mean(((hard - y)[m]) ** 2))),
                 rmse_field=float(np.sqrt(np.mean(((fld - y)[m]) ** 2))),
                 rmse_hold=float(np.sqrt(np.mean(((hold - y)[m]) ** 2))),
                 model_vs_field=float(np.sqrt(np.mean(((soft - fld)[m]) ** 2))),
                 gr_misfit_truth=gr_misfit(d, np.where(m, y, soft)), gr_misfit_pred=gr_misfit(d, soft),
                 gr_missing=float(np.mean(~np.isfinite(d["GR"][K:]))),
                 dmed_ft=float(np.median(NB[w]["dmed"][K:])), onset_ft=onset(md[m], e))
        r.update(decompose(md[m], e))
        rows.append(r)
    rows.sort(key=lambda r: -r["se_soft"])
    tot_se = sum(r["se_soft"] for r in rows)
    tot_n = sum(r["n"] for r in rows)
    cum = 0.0
    for i, r in enumerate(rows):
        cum += r["se_soft"]
        r["rank"], r["cum_share"] = i + 1, cum / tot_se

    def label(r):
        if r["gr_misfit_pred"] <= 1.05 * r["gr_misfit_truth"]:
            g = "GR alias (prediction fits GR as well as truth)"
        else:
            g = "GR prefers truth"
        f = "followed field" if r["model_vs_field"] < 0.5 * r["rmse_soft"] else "left field"
        return g, f
    for r in rows:
        r["gr_class"], r["field_class"] = label(r)

    def summary(sub, name):
        n = sum(r["n"] for r in sub)
        se = sum(r["se_soft"] for r in sub)
        wavg = lambda k: float(sum(r[k] * r["se_soft"] for r in sub) / se)       # SE-weighted mean
        return dict(group=name, wells=len(sub), rmse=float(np.sqrt(se / n)), share_se=se / tot_se,
                    rmse_field=float(np.sqrt(sum(r["rmse_field"] ** 2 * r["n"] for r in sub) / n)),
                    offset=wavg("offset"), drift=wavg("drift"), resid=wavg("resid"),
                    gr_alias=float(np.mean([r["gr_class"].startswith("GR alias") for r in sub])),
                    followed_field=float(np.mean([r["field_class"] == "followed field" for r in sub])),
                    field_better=float(np.mean([r["rmse_field"] < r["rmse_soft"] for r in sub])),
                    onset_median_ft=float(np.nanmedian([r["onset_ft"] for r in sub])),
                    length_median_ft=float(np.median([r["length_ft"] for r in sub])),
                    gr_missing=float(np.mean([r["gr_missing"] for r in sub])),
                    dmed_median_ft=float(np.median([r["dmed_ft"] for r in sub])))
    S = [summary(rows, "all"), summary(rows[:20], "worst 20"), summary(rows[:50], "worst 50"),
         summary(rows[50:], "rest (723)")]
    out = dict(pooled_rmse=float(np.sqrt(tot_se / tot_n)), groups=S, worst=rows[:50])
    json.dump(out, open(os.path.join(a.out, "mispredictions.json"), "w"), indent=1, default=float)
    json.dump(rows, open(os.path.join(a.out, "per_well.json"), "w"), default=float)
    print(json.dumps(S, indent=1, default=float))
    print("worst 20:")
    for r in rows[:20]:
        print(f"{r['rank']:3d} {r['well']} rmse {r['rmse_soft']:6.1f} field {r['rmse_field']:6.1f} hold {r['rmse_hold']:6.1f}"
              f" cum {r['cum_share']:.2f} off/drift/res {r['offset']:.2f}/{r['drift']:.2f}/{r['resid']:.2f}"
              f" onset {r['onset_ft']:7.0f} GR truth/pred {r['gr_misfit_truth']:5.1f}/{r['gr_misfit_pred']:5.1f}"
              f" | {r['gr_class'][:8]} | {r['field_class']}")
    plot(W, oof, NB, rows[:a.plots], a.out)


def plot(W, oof, NB, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    fig, axs = plt.subplots(n, 2, figsize=(14, 2.6 * n), gridspec_kw=dict(width_ratios=[3, 1]))
    for ax, r in zip(axs, rows):
        w, d = r["well"], W[r["well"]]
        K = d["K"]
        md = d["MD"]
        y = d["TVT"]
        ax[0].plot(md[:K], d["TVT_input"][:K], color="0.5", lw=1, label="known")
        ax[0].plot(md[K:], y[K:], "k", lw=1.4, label="truth")
        ax[0].plot(md[K:], oof[w]["soft"], color="tab:blue", lw=1, label="model (soft)")
        ax[0].plot(md[K:], oof[w]["hard"], color="tab:cyan", lw=0.7, ls="--", label="model (hard)")
        ax[0].plot(md[K:], NB[w]["path"], color="tab:orange", lw=1, label="neighbour field")
        ax[0].invert_yaxis()
        ax[0].set_xlim(md[max(0, K - 800)], md[-1])
        ax[0].set_ylabel("TVT (ft)", fontsize=7)
        ax[0].set_title(f"#{r['rank']} {w}: model {r['rmse_soft']:.1f} ft, field {r['rmse_field']:.1f}, "
                        f"hold {r['rmse_hold']:.1f}; error = {r['offset']:.0%} offset, {r['drift']:.0%} drift; "
                        f"{r['gr_class'][:8]}, {r['field_class']}", fontsize=8)
        if r["rank"] == 1:
            ax[0].legend(fontsize=6, ncol=5)
        tt, tg = gr_reference(d)
        lo, hi = np.nanmin(y[K:]) - 20, np.nanmax(y[K:]) + 20
        k = (tt > lo) & (tt < hi)
        ax[1].plot(tg[k], tt[k], color="0.3", lw=0.8)
        g = smooth(d["GR"])[K:]
        ax[1].scatter(g[::25], y[K:][::25], s=2, color="k", label="lateral GR at truth")
        ax[1].scatter(g[::25], oof[w]["soft"][::25], s=2, color="tab:blue", label="at model")
        ax[1].invert_yaxis()
        ax[1].set_ylim(hi, lo)
        ax[1].set_xlabel("GR (API)", fontsize=7)
        if r["rank"] == 1:
            ax[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "worst_wells.png"), dpi=110)


if __name__ == "__main__":
    main()
