"""Sanity checks after Karpathy's "A Recipe for Training Neural Networks" (2019), applied to the ssv model.

Each check states its hypothesis and prints PASS / FAIL / INFO. Runs on a CPU with a subset of wells.

    python -m recipe.recipe init        # loss at init = hand-crafted cost; init beats dumb baselines
    python -m recipe.recipe graddep     # gradients of well i depend only on the inputs of well i (batch mixing)
    python -m recipe.recipe viz         # tensors just before the net: candidate inputs at the truth vs off it
    python -m recipe.recipe overfit     # a handful of wells can be fitted to near the lattice oracle
    python -m recipe.recipe zero        # input-independent baselines: zeroed GR / neighbour / all inputs
    python -m recipe.recipe capacity    # training loss falls as the model gets bigger
    python -m recipe.recipe lr          # constant learning rate sweep (no decay)

Outputs go to $RECIPE_OUT (default ../work/recipe): one JSON per check, PNG figures, prediction dynamics.
"""
import json
import math
import os
import pickle
import sys
import time
import numpy as np
import torch
from ssv.config import Config
from ssv.data import load_split, split_names
from ssv.features import prep, to_torch, gr_stats, Lattice, raw_inputs, NCH, NSC
from ssv.model import SSVNet, fit_stats, batch_costs, rows_tvt, decode, prediction_rows
from ssv.dp import forward_backward
from ssv.train import batch_loss, evaluate
from ssv.baselines import hold_tvt, hold_s_trend, lattice_oracle
from ssv import neighbours

OUT = os.environ.get("RECIPE_OUT", os.path.join(os.path.dirname(__file__), "..", "..", "work", "recipe"))
os.makedirs(OUT, exist_ok=True)
SEQ_NAMES = ["g (lateral GR)", "t (reference GR)", "g - t", "dnb (field offset)", "inc (in segment)", "nan (GR missing)",
             "dnear (km)"]
torch.set_num_threads(int(os.environ.get("RECIPE_THREADS", "4")))
_W = None


def wells():
    global _W
    if _W is None:
        cache = os.path.join(OUT, "train_wells.pkl")
        if os.path.exists(cache):
            _W = pickle.load(open(cache, "rb"))
        else:
            _W = load_split("train")
            pickle.dump(_W, open(cache, "wb"))
    return _W


def setup(cfg, n_tr, n_va, seed=0):
    """Prepared tensors of n_tr training and n_va validation wells of cfg.fold (deterministic subset)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    W = wells()
    tr, va = split_names(W, cfg.fold, cfg.n_folds, cfg.fold_seed)
    rs = np.random.RandomState(seed)
    tr = list(rs.choice(tr, n_tr, replace=False)) if n_tr < len(tr) else tr
    va = list(rs.choice(va, n_va, replace=False)) if n_va < len(va) else va
    NB = neighbours.train_cache(W, os.path.join(OUT, "nb_train.pkl"), cfg.n_folds, cfg.fold_seed)
    gmu, gsd = gr_stats({w: W[w] for w in split_names(W, cfg.fold, cfg.n_folds, cfg.fold_seed)[0]})
    P = {w: to_torch(prep(w, W[w], NB[w], cfg, gmu, gsd), "cpu") for w in tr + va}
    lat = Lattice(cfg, "cpu")
    stats = fit_stats([P[w] for w in tr], lat, cfg, seed=seed)
    return W, tr, va, P, lat, stats


def rmse_rows(W, names, fn):
    se = n = 0.0
    for w in names:
        d = W[w]
        y = d["TVT"][d["K"]:]
        m = np.isfinite(y)
        se += float(((fn(d) - y)[m] ** 2).sum())
        n += m.sum()
    return math.sqrt(se / n)


BUDGET = float(os.environ.get("RECIPE_BUDGET", "1e9"))   # seconds per process; checkpoint and exit(3) when reached
T_START = time.time()


class Resume(Exception):
    pass


def train(cfg, P, tr, va, lat, stats, steps=None, epochs=None, const_lr=None, track=(), log=None, ckpt=None):
    """Minimal copy of ssv.train's loop (same loss), with optional constant LR, fixed-well tracking and
    checkpoint/resume for machines that limit the run time of one process (RECIPE_BUDGET)."""
    net = SSVNet(cfg, stats)
    opt = torch.optim.AdamW(net.parameters(), lr=const_lr or cfg.lr, weight_decay=cfg.weight_decay)
    B = cfg.batch_wells
    rpw = float(np.mean([float(P[w]["lm"].sum()) for w in tr]))
    rs = np.random.RandomState(cfg.seed)
    total = steps or epochs * math.ceil(len(tr) / B)
    hist, dyn, st = [], {w: [] for w in track}, 0
    cur = None                      # position inside the current epoch: order, next batch index, running sums
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); rs.set_state(ck["rs"])
        hist, dyn, st, cur = ck["hist"], ck["dyn"], ck["st"], ck.get("cur")
        print("resumed at step", st, flush=True)

    def maybe_stop():
        if ckpt and time.time() - T_START > BUDGET:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), rs=rs.get_state(), hist=hist, dyn=dyn,
                            st=st, cur=cur), ckpt)
            raise Resume(ckpt)

    while st < total or cur is not None:
        if cur is None:
            cur = dict(order=list(rs.permutation(tr)), i=0, se=0.0, n=0.0)
        while cur["i"] < len(cur["order"]) and st < total:
            maybe_stop()
            ps = [dict(P[w]) for w in cur["order"][cur["i"]:cur["i"] + B]]
            if const_lr is None:
                for g_ in opt.param_groups:
                    g_["lr"] = cfg.lr * (cfg.lr_min_frac + (1 - cfg.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * st / total)))
            net.train()
            cost, tau, tau0 = batch_costs(net, ps, lat)
            Sb = forward_backward(cost, tau, tau0, net.logT.exp(), lat.KC, lat.MV)
            loss, se, n = batch_loss(rows_tvt(Sb, ps, lat), ps, cfg.loss_norm, rpw)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            opt.step()
            st += 1
            cur["i"] += B
            cur["se"] += float(se.detach())
            cur["n"] += float(n)
        maybe_stop()
        rec = dict(step=st, train_rmse=round(math.sqrt(cur["se"] / max(cur["n"], 1)), 3))
        if va:
            rec["val"] = evaluate(net, P, va, lat, B)
        for w in track:
            with torch.no_grad():
                dyn[w].append(prediction_rows(decode(net, [P[w]], lat)[0], P[w]).numpy())
        hist.append(rec)
        cur = None
        print(json.dumps(rec), flush=True)
        if log:
            log.write(json.dumps(rec) + "\n"); log.flush()
    return net, hist, dyn


def save(name, obj):
    json.dump(obj, open(os.path.join(OUT, name + ".json"), "w"), indent=1, default=float)
    print("saved", os.path.join(OUT, name + ".json"))


# ------------------------------------------------------------------------------------------------- checks
def check_init(n=40):
    """Untrained net = hand-crafted misfit cost with zero transitions. Its RMSE must equal the hand-cost decoder
    and should beat input-independent baselines (hold TVT, trend) on the same wells."""
    cfg = Config(fold=0)
    W, tr, va, P, lat, stats = setup(cfg, 40, n)
    net = SSVNet(cfg, stats)
    with torch.no_grad():
        assert all(float(q.abs().sum()) == 0 for q in net.tau[2].parameters()), "transition head not zero at init"
        r = evaluate(net, P, va, lat, cfg.batch_wells)
        cfg_nm = Config(fold=0, momentum=False)
        net_nm = SSVNet(cfg_nm, stats)
        net_nm.load_state_dict(net.state_dict())
        r_nm = evaluate(net_nm, P, va, lat, cfg.batch_wells)
    base = dict(hold_tvt=rmse_rows(W, va, hold_tvt), trend=rmse_rows(W, va, hold_s_trend),
                oracle=rmse_rows(W, va, lambda d: lattice_oracle(d, cfg)))
    res = dict(n_val=len(va), init_second_order=r, init_first_order=r_nm, baselines=base,
               same_as_first_order=abs(r["hard"] - r_nm["hard"]) < 1e-3,
               init_beats_hold=r["soft"] < base["hold_tvt"])
    print("INIT", json.dumps(res, default=float))
    print("PASS" if res["same_as_first_order"] else "FAIL", "zero transition head = first-order hand-cost decoder")
    print("INFO" if res["init_beats_hold"] else "WARN", "init vs hold-TVT:", r["soft"], base["hold_tvt"])
    save("init", res)


def check_graddep():
    """Loss = sum of the prediction of well 0 in a batch of 4: gradients w.r.t. the inputs of wells 1-3 must be 0."""
    cfg = Config(fold=0)
    W, tr, va, P, lat, stats = setup(cfg, 8, 1)
    net = SSVNet(cfg, stats)
    with torch.no_grad():                        # non-trivial weights so every path carries gradient
        for q in net.parameters():
            q.add_(0.05 * torch.randn_like(q))
    ps = []
    for w in tr[:4]:
        p = dict(P[w])
        for k in ("g", "snb", "off"):
            p[k] = p[k].clone().requires_grad_(True)
        ps.append(p)
    cost, tau, tau0 = batch_costs(net, ps, lat)
    Sb = forward_backward(cost, tau, tau0, net.logT.exp(), lat.KC, lat.MV)
    pred = rows_tvt(Sb, ps, lat)
    pred[0].sum().backward()
    g = {f"well{i}_{k}": float(ps[i][k].grad.abs().sum()) if ps[i][k].grad is not None else 0.0
         for i in range(4) for k in ("g", "snb", "off")}
    ok = all(v == 0 for k, v in g.items() if not k.startswith("well0")) and g["well0_g"] > 0
    print("GRADDEP", json.dumps(g))
    print("PASS" if ok else "FAIL", "prediction of well 0 depends only on well 0's inputs; wells padded in the batch "
          "(different lengths) do not leak")
    save("graddep", dict(grads=g, ok=ok, lengths=[int(p["C"]) for p in ps]))


def check_viz(n_wells=30):
    """The exact tensors the segment-cost network sees, at the true segment and at segments 5 / 10 / 20 ft off it.
    Also: distributions of every standardized input over all candidates (should be roughly mean 0, std 1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = Config(fold=0)
    W, tr, va, P, lat, stats = setup(cfg, n_wells, 1)
    net = SSVNet(cfg, stats)
    mu, sd = net.seq_mu.numpy(), net.seq_sd.numpy()
    # one chunk in the middle of the prediction zone of one well
    p = P[tr[0]]
    D, KC, MV = lat.D, lat.KC, lat.MV
    c = p["C"] // 2
    S = (p["y"] - p["off"]).numpy()
    a_true = int(round(S[c * D])) + KC
    m_true = int(np.clip(round(S[min((c + 1) * D, len(S) - 1)] - S[c * D]), -MV, MV)) + MV
    seq, scal = raw_inputs(p, torch.tensor([c]), lat, net.clip, cfg.tw_step)
    seq = ((seq - net.seq_mu) / net.seq_sd)[0].numpy()          # [NA, NM, NPE, NCH]
    fig, ax = plt.subplots(NCH, 1, figsize=(8, 12), sharex=True)
    x = lat.REL.numpy()
    for k in range(NCH):
        for off_, col in ((0, "k"), (5, "tab:blue"), (10, "tab:orange"), (20, "tab:red")):
            a = int(np.clip(a_true + off_, 0, 2 * KC))
            ax[k].plot(x, seq[a, m_true, :, k], color=col, lw=1.2 if off_ == 0 else 0.8,
                       label="truth" if off_ == 0 else f"+{off_} ft")
        ax[k].set_ylabel(SEQ_NAMES[k], fontsize=7)
        ax[k].axvspan(0, D, color="0.9", zorder=0)
    ax[0].legend(fontsize=7, ncol=4)
    ax[-1].set_xlabel("MD relative to segment start (ft); grey = the segment itself")
    fig.suptitle(f"well {p['w']}, chunk {c}: standardized inputs at the true segment and off it", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "viz_candidate_inputs.png"), dpi=130)
    # distributions over all candidates of random chunks
    rs = np.random.RandomState(0)
    allseq, allsc = [], []
    for w in tr[:n_wells]:
        q = P[w]
        cs = torch.from_numpy(rs.choice(q["C"], min(3, q["C"]), replace=False))
        s_, c_ = raw_inputs(q, cs, lat, net.clip, cfg.tw_step)
        v = lat.VALID[None].expand(len(cs), -1, -1)
        allseq.append(((s_[v] - net.seq_mu) / net.seq_sd).reshape(-1, NCH)[::7])
        allsc.append(((c_[v] - net.sc_mu) / net.sc_sd)[::3])
    A, Cc = torch.cat(allseq).numpy(), torch.cat(allsc).numpy()
    fig, ax = plt.subplots(2, max(NCH, NSC), figsize=(16, 5))
    summ = {}
    for k in range(NCH):
        ax[0, k].hist(np.clip(A[:, k], -6, 6), 60, color="tab:blue"); ax[0, k].set_title(SEQ_NAMES[k], fontsize=7)
        summ[f"seq_{k}"] = dict(mean=float(A[:, k].mean()), std=float(A[:, k].std()), p01=float(np.percentile(A[:, k], 1)),
                                p99=float(np.percentile(A[:, k], 99)))
    for k in range(NSC):
        ax[1, k].hist(np.clip(Cc[:, k], -6, 6), 60, color="tab:green"); ax[1, k].set_title(f"scalar {k}", fontsize=7)
        summ[f"sc_{k}"] = dict(mean=float(Cc[:, k].mean()), std=float(Cc[:, k].std()), p01=float(np.percentile(Cc[:, k], 1)),
                               p99=float(np.percentile(Cc[:, k], 99)))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "viz_input_distributions.png"), dpi=110)
    bad = {k: v for k, v in summ.items() if not k.endswith(("_4", "_5")) and (abs(v["mean"]) > 0.5 or not 0.3 < v["std"] < 3)}
    print("VIZ", json.dumps(summ))
    print("PASS" if not bad else "WARN", "standardized inputs ~N(0,1) except indicator channels;", "off:", list(bad))
    save("viz", dict(summary=summ, off=bad, well=p["w"], chunk=c))


def check_overfit(n=2, steps=100):
    """The two shortest wells of a random 40, no weight decay, constant LR 3e-3: the training RMSE must fall far
    below its value at init (towards the lattice oracle). If it plateaus, the model or the loss cannot fit labels."""
    cfg = Config(fold=0, weight_decay=0.0, batch_wells=n)
    W, tr, va, P, lat, stats = setup(cfg, 40, 0)
    tr = sorted(tr, key=lambda w: P[w]["C"])[:n]
    oracle = rmse_rows(W, tr, lambda d: lattice_oracle(d, cfg))
    init = evaluate(SSVNet(cfg, stats), P, tr, lat, n)
    log = open(os.path.join(OUT, "overfit2_log.jsonl"), "a")
    net, hist, dyn = train(cfg, P, tr, [], lat, stats, steps=steps, const_lr=3e-3, track=tr, log=log,
                           ckpt=os.path.join(OUT, "overfit2_ckpt.pt"))
    final = evaluate(net, P, tr, lat, n)
    res = dict(wells=tr, chunks=[int(P[w]["C"]) for w in tr], oracle=oracle, init=init, final=final,
               curve=[h["train_rmse"] for h in hist])
    print("OVERFIT", json.dumps(res, default=float))
    print("PASS" if final["soft"] < 0.5 * init["soft"] else "FAIL", f"train RMSE {init['soft']} -> {final['soft']}"
          f" (lattice oracle {oracle:.2f})")
    save("overfit", res)
    plot_dynamics(W, P, dyn, "overfit")


def plot_dynamics(W, P, dyn, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for w, preds in dyn.items():
        d = W[w]
        md = d["MD"][d["K"]:]
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.plot(md, d["TVT"][d["K"]:], "k", lw=1.5, label="truth")
        cm = plt.get_cmap("viridis")
        for i, t in enumerate(preds):
            ax.plot(md, t, color=cm(i / max(len(preds) - 1, 1)), lw=0.7, alpha=0.8)
        ax.set_xlabel("MD (ft)"); ax.set_ylabel("TVT (ft)"); ax.invert_yaxis()
        ax.set_title(f"{tag}: predictions of well {w} during training (dark = early, yellow = late)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"dynamics_{tag}_{w}.png"), dpi=120)


def run_variant(tag, cfg, n_tr, n_va, epochs, **kw):
    done = os.path.join(OUT, f"{tag}_result.json")
    if os.path.exists(done):
        return json.load(open(done))
    W, tr, va, P, lat, stats = setup(cfg, n_tr, n_va)
    log = open(os.path.join(OUT, f"{tag}_log.jsonl"), "a")
    net, hist, dyn = train(cfg, P, tr, va, lat, stats, epochs=epochs, track=(va or tr)[:1], log=log,
                           ckpt=os.path.join(OUT, f"{tag}_ckpt.pt"), **kw)
    plot_dynamics(W, P, dyn, tag)
    res = dict(final=hist[-1], curve=hist)
    json.dump(res, open(done, "w"), default=float)
    return res


def check_zero(n_tr=24, n_va=24, epochs=3):
    """Input-independent baselines: the full model must beat (a) no GR, (b) no neighbour field, (c) no inputs at all
    (only the lattice, momentum and position)."""
    res = {}
    for tag, kw in [("full", {}), ("no_gr", dict(gr=False)), ("no_nb", dict(neighbour=False)),
                    ("no_inputs", dict(gr=False, neighbour=False, position=False))]:
        res[tag] = run_variant("zero_" + tag, Config(fold=0, **kw), n_tr, n_va, epochs)
        print(tag, res[tag]["final"], flush=True)
        save("zero", res)
    f = res["full"]["final"]["val"]["soft"]
    for k in ("no_gr", "no_nb", "no_inputs"):
        v = res[k]["final"]["val"]["soft"]
        print("PASS" if f < v else "FAIL", f"full {f} < {k} {v}")


def check_capacity(n_tr=16, epochs=6):
    """Training loss must fall as the segment network gets bigger (same data, same steps)."""
    res = {}
    for h, m in [(8, 16), (32, 64), (96, 192)]:
        res[f"h{h}"] = run_variant(f"cap_h{h}", Config(fold=0, hidden=h, mlp=m, weight_decay=0.0), n_tr, 0, epochs)
        print(h, res[f"h{h}"]["final"], flush=True)
        save("capacity", res)
    tr_ = [res[k]["final"]["train_rmse"] for k in ("h8", "h32", "h96")]
    print("PASS" if tr_[0] >= tr_[1] >= tr_[2] else "WARN", "train RMSE by size", tr_)


def check_lr(n_tr=24, n_va=24, epochs=3):
    """Constant learning rates (no decay), as the recipe asks before tuning schedules."""
    res = {}
    for lr in (3e-4, 1e-3, 3e-3):
        res[str(lr)] = run_variant(f"lr_{lr}", Config(fold=0), n_tr, n_va, epochs, const_lr=lr)
        print(lr, res[str(lr)]["final"], flush=True)
        save("lr", res)


if __name__ == "__main__":
    try:
        {"init": check_init, "graddep": check_graddep, "viz": check_viz, "overfit": check_overfit, "zero": check_zero,
     "capacity": check_capacity, "lr": check_lr}[sys.argv[1]]()
    except Resume as e:
        print("RESUME", e, flush=True)
        sys.exit(3)
