#!/usr/bin/env python3
"""
make_results.py - rebuild every table, statistic and figure used in the CAPS-Net
paper and slides directly from the run folders written by MMPC_CAPS_v2.ipynb.

Nothing in the outputs is typed in by hand: all numbers come from
  runs/**/summary.json, eval_log.csv, train_log.csv, confusion_matrix.csv,
  selection_history.csv, selected_hparams.json, caps_selected.json
and (for the illustration of the views) cache/UCM_224_img.npy + UCM_224_meta.json.

Usage
-----
  python make_results.py --runs <dir1> [<dir2> ...] --out <output dir>

  <dirN> are MMPC_CAPS_v2 folders. Several may be given because the Google
  Drive download of the project arrives in parts (…-1-001, …-1-003, …-1-004);
  the parts are merged by relative path (no file exists in two parts).

Outputs (in --out)
------------------
  tables/*.csv            all runs + every table of the paper
  stats.json              paired tests (t-test per setting, Wilcoxon pooled)
  latex_rows.txt          table rows in LaTeX, copied verbatim into the .tex files
  figures/*.pdf, *.png    vector figures for Overleaf + PNG previews
"""
import argparse
import json
import os
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------
# constants copied from the notebook's config cell (PAPER_TARGETS etc.)
# --------------------------------------------------------------------------
SETTINGS = [("UCM", 0.5), ("UCM", 0.8), ("AID", 0.2), ("AID", 0.5), ("NWPU", 0.1), ("NWPU", 0.2)]
PAPER_TARGETS = {("UCM", 0.5): (98.86, 0.17), ("UCM", 0.8): (99.78, 0.12),
                 ("AID", 0.2): (95.38, 0.20), ("AID", 0.5): (97.52, 0.13),
                 ("NWPU", 0.1): (92.75, 0.19), ("NWPU", 0.2): (94.88, 0.15)}
ABLATION_TARGETS = {"A_resnet50": 90.25, "B_mm": 91.36, "C_pl": 89.81, "D_mmpc_full": 92.75}
NICE = {"D_mmpc_full": "MMPC-Net (reproduced)", "D_cos": "MMPC-Net + cosine LR",
        "G_caps_full": "CAPS-Net (ours)"}

# colours: reference categorical palette, first three slots (validated all-pairs, light mode)
C_D, C_COS, C_G = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
STYLE = {"D_mmpc_full": dict(color=C_D, marker="o", ls="-"),
         "D_cos": dict(color=C_COS, marker="s", ls="--"),
         "G_caps_full": dict(color=C_G, marker="^", ls="-")}

COL1, COL2 = 3.5, 7.16   # IEEE column / page width in inches
SLIDE = False            # True -> slide versions (smaller canvas, so text is relatively larger), saved to figures_slides/


def fs(paper, slide):
    """figure size for the paper or for the slides"""
    return slide if SLIDE else paper


def set_style(base=8):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": base - 1, "ytick.labelsize": base - 1, "legend.fontsize": base - 1,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.1, "lines.markersize": 3.2, "mathtext.fontset": "stix",
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType (IEEE PDF eXpress)
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def build_index(roots):
    idx = {}
    for r in roots:
        for dp, _, fn in os.walk(r):
            for f in fn:
                rel = os.path.relpath(os.path.join(dp, f), r).replace("\\", "/")
                idx.setdefault(rel, os.path.join(dp, f))
    return idx


def load_runs(idx):
    rows = []
    for rel, p in idx.items():
        if not (rel.startswith("runs/") and rel.endswith("/summary.json")):
            continue
        s = json.load(open(p))
        d = rel[: -len("summary.json")]
        f, b = s["final"], s["best_test_epoch"]
        dg = s.get("diag_bn_recal") or {}
        rows.append(dict(
            rel_dir=d, group=s.get("group", s["phase"]), phase=s["phase"], dataset=s["dataset"],
            ratio=s["ratio"], variant=s["variant"], tag=s.get("tag", ""), seed=s["seed"],
            status=s["status"], epochs=s["epochs_done"], split=s["split_md5"],
            n_train=s["n_train"], n_val=s["n_val"], n_test=s["n_test"],
            OA_final=f["OA_eq10"], AA_final=f["AA_eq10"], OA_best=b["OA_eq10"], best_epoch=b["epoch"],
            S1=f.get("OA_stage1"), S2=f.get("OA_stage2"), S3=f.get("OA_stage3"), S4=f.get("OA_stage4"),
            OA_logitavg=f["OA_logitavg"], OA_S234=f.get("OA_stages234"),
            OA_bnrecal=dg.get("OA_eq10"),
            val_final=(s.get("final_val") or {}).get("OA_eq10"),
            runtime_min=s["runtime_min"], gpu=s["gpu"],
            eval_log=idx.get(d + "eval_log.csv"), train_log=idx.get(d + "train_log.csv"),
            cm=idx.get(d + "confusion_matrix.csv")))
    return pd.DataFrame(rows).sort_values(["group", "dataset", "ratio", "variant", "tag", "seed"]).reset_index(drop=True)


def sel(R, v, d, r):
    return R[(R.group == "main") & (R.status == "FULL") & (R.variant == v) & (R.dataset == d) &
             (np.isclose(R.ratio, r))].set_index("seed").sort_index()


def ms(x, nd=2):
    x = np.asarray(x, float)
    return (x.mean(), x.std(ddof=1)) if len(x) > 1 else (x.mean(), float("nan"))


def fmt_pm(x, nd=2):
    m, s = ms(x)
    return f"{m:.{nd}f} $\\pm$ {s:.{nd}f}" if not np.isnan(s) else f"{m:.{nd}f}"


def label(d, r):
    return f"{d} {int(round(r * 100))}%"


# --------------------------------------------------------------------------
# tables + statistics
# --------------------------------------------------------------------------
def build_tables(R, out):
    tdir = os.path.join(out, "tables"); os.makedirs(tdir, exist_ok=True)
    R.drop(columns=["eval_log", "train_log", "cm"]).to_csv(os.path.join(tdir, "all_runs.csv"), index=False)
    latex, js = [], OrderedDict()

    # ---- main table: paper vs reproduction vs D_cos vs CAPS (final + best) ----
    main_rows = []
    latex.append("% ===== Table: main results (final-epoch OA, mean +- sample std over 3 seeds) =====")
    for d, r in SETTINGS:
        D, C, G = sel(R, "D_mmpc_full", d, r), sel(R, "D_cos", d, r), sel(R, "G_caps_full", d, r)
        assert list(D.index) == list(G.index) == list(C.index) == [0, 1, 2], (d, r)
        for s_ in D.index:   # paired runs must share the split (same seed -> same split md5)
            assert D.loc[s_, "split"] == G.loc[s_, "split"] == C.loc[s_, "split"]
        p = PAPER_TARGETS[(d, r)]
        row = dict(setting=label(d, r), n_train=int(D.n_train.iloc[0]), n_test=int(D.n_test.iloc[0]),
                   paper=f"{p[0]:.2f} +- {p[1]:.2f}")
        for tag, T in (("D", D), ("Dcos", C), ("G", G)):
            for k in ("OA_final", "OA_best", "AA_final"):
                m, s = ms(T[k]); row[f"{tag}_{k}_mean"] = m; row[f"{tag}_{k}_std"] = s
            row[f"{tag}_best_epochs"] = ",".join(str(int(e)) for e in T.best_epoch)
            row[f"{tag}_runtime_min"] = T.runtime_min.mean()
        row["delta_G_D"] = row["G_OA_final_mean"] - row["D_OA_final_mean"]
        row["delta_Dcos_D"] = row["Dcos_OA_final_mean"] - row["D_OA_final_mean"]
        row["delta_G_Dcos"] = row["G_OA_final_mean"] - row["Dcos_OA_final_mean"]
        row["gap_D_paper"] = row["D_OA_final_mean"] - p[0]
        row["gap_G_paper"] = row["G_OA_final_mean"] - p[0]
        row["gap_Dbest_paper"] = row["D_OA_best_mean"] - p[0]
        row["gap_Gbest_paper"] = row["G_OA_best_mean"] - p[0]
        main_rows.append(row)
        latex.append(f"{label(d, r).replace('%', '\\%')} & {p[0]:.2f} $\\pm$ {p[1]:.2f} & "
                     f"{fmt_pm(D.OA_final)} & {fmt_pm(D.OA_best)} & {fmt_pm(C.OA_final)} & "
                     f"\\textbf{{{fmt_pm(G.OA_final)}}} & {fmt_pm(G.OA_best)} \\\\")
    TM = pd.DataFrame(main_rows); TM.to_csv(os.path.join(tdir, "table_main.csv"), index=False)
    js["main"] = TM.round(4).to_dict(orient="records")

    # ---- per-seed paired table + statistics ----
    latex.append("% ===== per-seed paired deltas (final OA) =====")
    st_rows, allGD, allGC, allCD = [], [], [], []
    for d, r in SETTINGS:
        D, C, G = sel(R, "D_mmpc_full", d, r), sel(R, "D_cos", d, r), sel(R, "G_caps_full", d, r)
        gd = (G.OA_final - D.OA_final).values
        gc = (G.OA_final - C.OA_final).values
        cd = (C.OA_final - D.OA_final).values
        allGD += list(gd); allGC += list(gc); allCD += list(cd)
        t_gd = stats.ttest_rel(G.OA_final.values, D.OA_final.values)
        t_gc = stats.ttest_rel(G.OA_final.values, C.OA_final.values)
        spread = max(D.OA_final.std(ddof=1), G.OA_final.std(ddof=1))
        rule = bool((gd > 0).all() and gd.mean() > spread)   # the notebook's own decision rule (Table C)
        n_test = int(D.n_test.iloc[0])
        st_rows.append(dict(setting=label(d, r), n_test=n_test,
                            D=list(np.round(D.OA_final.values, 2)), Dcos=list(np.round(C.OA_final.values, 2)),
                            G=list(np.round(G.OA_final.values, 2)),
                            dGD=list(np.round(gd, 2)), dGD_mean=gd.mean(), dGD_std=gd.std(ddof=1),
                            t_GD=t_gd.statistic, p_GD=t_gd.pvalue,
                            dGC=list(np.round(gc, 2)), dGC_mean=gc.mean(), dGC_std=gc.std(ddof=1),
                            t_GC=t_gc.statistic, p_GC=t_gc.pvalue,
                            dCD_mean=cd.mean(), notebook_rule_improvement=rule,
                            one_test_image_pct=100.0 / n_test))
        latex.append(f"{label(d, r).replace('%', '\\%')} & " + ", ".join(f"{x:+.2f}" for x in gd) +
                     f" & {gd.mean():+.2f} $\\pm$ {gd.std(ddof=1):.2f} & {t_gd.statistic:.2f} & {fmt_p(t_gd.pvalue)} & "
                     + ", ".join(f"{x:+.2f}" for x in gc) +
                     f" & {gc.mean():+.2f} & {fmt_p(t_gc.pvalue)} \\\\")
    ST = pd.DataFrame(st_rows)
    ST["p_GD_holm"] = holm(ST.p_GD.values)     # Holm-Bonferroni over the six settings
    ST["p_GC_holm"] = holm(ST.p_GC.values)
    ST.to_csv(os.path.join(tdir, "table_paired_stats.csv"), index=False)
    latex.append("% ===== significance table rows: setting & per-seed dGD & mean+-sd & t & p & p_Holm =====")
    for _, row in ST.iterrows():
        latex.append(f"{row.setting.replace('%', '\\%')} & " + ", ".join(f"{x:+.2f}" for x in row.dGD) +
                     f" & {row.dGD_mean:+.2f} $\\pm$ {row.dGD_std:.2f} & {row.t_GD:.2f} & {fmt_p(row.p_GD)} & "
                     f"{fmt_p(row.p_GD_holm)} & {row.dGC_mean:+.2f} & {fmt_p(row.p_GC)} \\\\")
    allGD, allGC, allCD = map(np.asarray, (allGD, allGC, allCD))
    w_gd = stats.wilcoxon(allGD, alternative="two-sided", method="exact")
    w_gc = stats.wilcoxon(allGC, alternative="two-sided", zero_method="wilcox")   # zero diffs dropped
    w_cd = stats.wilcoxon(allCD, alternative="two-sided", method="exact")
    nz = allGC[allGC != 0]
    js["paired"] = ST.round(6).to_dict(orient="records")
    js["pooled"] = dict(
        n_pairs=int(len(allGD)),
        G_minus_D=dict(n_positive=int((allGD > 0).sum()), mean=float(allGD.mean()), median=float(np.median(allGD)),
                       wilcoxon_W=float(w_gd.statistic), wilcoxon_p_two_sided=float(w_gd.pvalue),
                       sign_test_p_two_sided=float(stats.binomtest(int((allGD > 0).sum()), len(allGD)).pvalue)),
        Dcos_minus_D=dict(n_positive=int((allCD > 0).sum()), mean=float(allCD.mean()),
                          wilcoxon_W=float(w_cd.statistic), wilcoxon_p_two_sided=float(w_cd.pvalue)),
        G_minus_Dcos=dict(n_positive=int((allGC > 0).sum()), n_zero=int((allGC == 0).sum()),
                          n_negative=int((allGC < 0).sum()), mean=float(allGC.mean()),
                          wilcoxon_W=float(w_gc.statistic), wilcoxon_p_two_sided=float(w_gc.pvalue),
                          n_nonzero=int(len(nz)),
                          sign_test_p_two_sided=float(stats.binomtest(int((nz > 0).sum()), len(nz)).pvalue)),
        G_minus_Dcos_AID_NWPU_only=_subset_stats(ST, ("AID", "NWPU")),
        G_minus_Dcos_UCM_only=_subset_stats(ST, ("UCM",)))

    # ---- ablation on NWPU 10% ----
    latex.append("% ===== ablation NWPU 10% (seed 0 for A,B,C; all seeds for D, D_cos, G) =====")
    ab = []
    for v in ["A_resnet50", "B_mm", "C_pl", "D_mmpc_full", "D_cos", "G_caps_full"]:
        T = sel(R, v, "NWPU", 0.1)
        s0 = T.loc[0]
        m, s = ms(T.OA_final)
        ab.append(dict(variant=v, n_seeds=len(T), seed0_final=s0.OA_final, seed0_best=s0.OA_best,
                       seed0_best_epoch=int(s0.best_epoch), mean_final=m, std_final=s,
                       mean_best=T.OA_best.mean(), paper=ABLATION_TARGETS.get(v),
                       seed0_S1=s0.S1, seed0_S4=s0.S4, runtime_min_seed0=s0.runtime_min))
        latex.append(f"{v} & {s0.OA_final:.2f} & {s0.OA_best:.2f} (ep {int(s0.best_epoch)}) & "
                     f"{(fmt_pm(T.OA_final) if len(T) > 1 else '--')} & {ABLATION_TARGETS.get(v, '--')} \\\\")
    TA = pd.DataFrame(ab); TA.to_csv(os.path.join(tdir, "table_ablation_nwpu10.csv"), index=False)
    js["ablation"] = TA.round(4).to_dict(orient="records")

    # ---- per-stage diagnostics (final epoch, mean over seeds) ----
    latex.append("% ===== per-stage OA (final), mean over 3 seeds: S1 S2 S3 S4 Eq10 logit-avg S2-4 BN-recal =====")
    sr = []
    for d, r in SETTINGS:
        for v in ("D_mmpc_full", "D_cos", "G_caps_full"):
            T = sel(R, v, d, r)
            row = dict(setting=label(d, r), variant=v)
            for k in ("S1", "S2", "S3", "S4", "OA_final", "OA_logitavg", "OA_S234", "OA_bnrecal", "AA_final"):
                row[k] = T[k].mean()
            sr.append(row)
            if v != "D_cos":
                latex.append(f"{label(d, r).replace('%', '\\%')} & {NICE[v]} & " +
                             " & ".join(f"{row[k]:.2f}" for k in ("S1", "S2", "S3", "S4", "OA_final",
                                                                  "OA_logitavg", "OA_S234", "OA_bnrecal")) + " \\\\")
    TS = pd.DataFrame(sr); TS.to_csv(os.path.join(tdir, "table_per_stage.csv"), index=False)
    js["per_stage"] = TS.round(4).to_dict(orient="records")

    # ---- phase 1 (pipeline sanity) and selection phases ----
    P1 = R[R.group == "P1"][["tag", "status", "epochs", "n_train", "n_val", "n_test", "val_final", "OA_final", "OA_best"]]
    P1.to_csv(os.path.join(tdir, "table_phase1.csv"), index=False)
    js["phase1"] = P1.round(4).to_dict(orient="records")
    SEL = R[R.group == "SEL"][["tag", "val_final", "OA_final", "n_train", "n_val", "n_test"]]
    SEL4 = R[R.group == "SEL4"][["tag", "val_final", "OA_final", "n_train", "n_val", "n_test"]]
    SEL.to_csv(os.path.join(tdir, "table_selection_phase15.csv"), index=False)
    SEL4.to_csv(os.path.join(tdir, "table_selection_phase4a.csv"), index=False)
    js["sel_phase15"] = SEL.round(4).to_dict(orient="records")
    js["sel_phase4a"] = SEL4.round(4).to_dict(orient="records")

    # ---- runtime ----
    rt = []
    for d, r in SETTINGS:
        rt.append(dict(setting=label(d, r), **{v: sel(R, v, d, r).runtime_min.mean() for v in
                                                ("D_mmpc_full", "D_cos", "G_caps_full")}))
    TR = pd.DataFrame(rt); TR.to_csv(os.path.join(tdir, "table_runtime_minutes.csv"), index=False)
    js["runtime_min"] = TR.round(2).to_dict(orient="records")
    js["gpus"] = sorted(R.gpu.unique().tolist())

    with open(os.path.join(out, "latex_rows.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(latex) + "\n")
    return js


def _subset_stats(ST, names):
    sub = ST[ST.setting.str.split().str[0].isin(names)]
    x = np.concatenate([np.asarray(v, float) for v in sub.dGC])
    nz = x[x != 0]
    return dict(n=int(len(x)), n_positive=int((x > 0).sum()), n_zero=int((x == 0).sum()),
                n_negative=int((x < 0).sum()), mean=float(x.mean()),
                sign_test_p_two_sided=float(stats.binomtest(int((nz > 0).sum()), len(nz)).pvalue) if len(nz) else None)


def holm(p):
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def fmt_p(p):
    if p < 1e-3:
        return f"{p:.1e}".replace("e-0", "e-")
    return f"{p:.3f}"


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def save(fig, out, name):
    fdir = os.path.join(out, "figures_slides" if SLIDE else "figures"); os.makedirs(fdir, exist_ok=True)
    fig.savefig(os.path.join(fdir, name + ".pdf"))
    fig.savefig(os.path.join(fdir, name + ".png"), dpi=300)
    plt.close(fig)


def eval_curves(R, v, d, r, col="test_OA_eq10"):
    T = sel(R, v, d, r)
    frames = []
    for s_, row in T.iterrows():
        e = pd.read_csv(row.eval_log)[["epoch", col]].set_index("epoch")[col].rename(s_)
        frames.append(e)
    M = pd.concat(frames, axis=1).sort_index()
    return M.index.values, M.mean(1).values, M.min(1).values, M.max(1).values


def fig_curves(R, out):
    fig, axes = plt.subplots(2, 3, figsize=fs((COL2, 3.55), (5.4, 3.25)), sharex=True)
    for ax, (d, r) in zip(axes.ravel(), SETTINGS):
        lo_all = []
        for v in ("D_mmpc_full", "D_cos", "G_caps_full"):
            ep, m, lo, hi = eval_curves(R, v, d, r)
            st = STYLE[v]
            ax.fill_between(ep, lo, hi, color=st["color"], alpha=0.14, lw=0)
            ax.plot(ep, m, color=st["color"], ls=st["ls"], marker=st["marker"],
                    markevery=max(1, len(ep) // 8), label=NICE[v], ms=2.6, mew=0)
            lo_all.append(m[ep >= 20].min())
        top = max(ax.get_ylim()[1], 0)
        ax.set_ylim(min(lo_all) - 0.6, top)
        ax.set_title(label(d, r), color=INK)
        ax.set_xlim(0, 200)
        ax.set_xticks([0, 50, 100, 150, 200])
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Test OA (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.035))
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.6, w_pad=0.8)
    save(fig, out, "fig_test_curves")


def fig_stages(R, out):
    """Dot/profile plot (not bars): OA of each stage head on intact test images, and the fused output."""
    keys = [("S1", "S1"), ("S2", "S2"), ("S3", "S3"), ("S4", "S4"), ("OA_final", "Fused")]
    xs = np.array([0, 1, 2, 3, 4.35])
    nr, nc = (2, 3) if SLIDE else (1, 6)
    fig, axes = plt.subplots(nr, nc, figsize=fs((COL2, 1.85), (5.4, 3.0)))
    axes = axes.ravel()
    for ax, (d, r) in zip(axes, SETTINGS):
        lo = min(sel(R, v, d, r)["S1"].mean() for v in ("D_mmpc_full", "G_caps_full"))
        hi = max(sel(R, v, d, r)[k].mean() for v in ("D_mmpc_full", "G_caps_full") for k, _ in keys)
        pad = (hi - lo) * 0.08
        fused = {v: sel(R, v, d, r)["OA_final"].mean() for v in ("D_mmpc_full", "G_caps_full")}
        # label positions for the fused values: keep them >= 9% of the axis range apart (no collisions)
        min_gap = (hi - lo + 2 * pad) * 0.075
        yD, yG = fused["D_mmpc_full"], fused["G_caps_full"]
        if yG - yD < min_gap:
            mid = (yG + yD) / 2
            yD, yG = mid - min_gap / 2, mid + min_gap / 2
        label_y = {"D_mmpc_full": yD, "G_caps_full": yG}
        for v in ("D_mmpc_full", "G_caps_full"):
            T = sel(R, v, d, r)
            vals = np.array([T[k].mean() for k, _ in keys])
            st = STYLE[v]
            ax.plot(xs[:4], vals[:4], color=st["color"], marker=st["marker"], ms=4.2, lw=1.1, label=NICE[v],
                    mec="white", mew=0.6, zorder=3)
            ax.plot(xs[4:], vals[4:], color=st["color"], marker=st["marker"], ms=5.0, lw=0, mec="white",
                    mew=0.6, zorder=4)
            ax.annotate(f"{vals[4]:.1f}", (xs[4] + 0.2, label_y[v]), va="center", fontsize=5.8, color=INK2)
        ax.axvline(3.68, color=GRID, lw=0.6)
        ax.set_xticks(xs); ax.set_xticklabels([n for _, n in keys])
        ax.set_xlim(-0.35, 5.6)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(label(d, r), color=INK)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=6.2)
    for k in range(0, len(axes), nc):
        axes[k].set_ylabel("Test OA (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04 if SLIDE else 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.95 if SLIDE else 0.93), w_pad=0.5)
    save(fig, out, "fig_per_stage")


def _dot_rows(ax, names, vals, kept, color_kept, xlabel, vline=None):
    y = np.arange(len(names))[::-1]
    for i, (yi, v, k) in enumerate(zip(y, vals, kept)):
        ax.plot([v], [yi], marker="o", ms=5.5, color=color_kept if k else "white",
                mec=color_kept if k else MUTED, mew=1.0, zorder=3, ls="none")
        tag = "  (start)" if i == 0 else ("  kept" if k else "")
        ax.annotate(f"{v:.2f}" + tag, (v, yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=6.3, color=INK if k else INK2)
    if vline is not None:
        ax.axvline(vline, color=GRID, lw=0.8, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def fig_selection(roots_idx, R, out):
    """Horizontal dot plots of the validation-based selection (Phase 1.5 and Phase 4a)."""
    h = pd.read_csv(roots_idx["selection_history.csv"])
    caps = json.load(open(roots_idx["caps_selected.json"]))
    rename = {"base": "Paper-literal base", "backbone_lr_mult": "Backbone LR x0.1", "grids": "View order (2,4,8)",
              "temperature": "Temperature 0.1", "lambdas": "Lambdas (.01,.03,.05,.1)", "bn_mode": "Frozen BN statistics",
              "head_loss": "Sigmoid-BCE heads", "freeze": "Freeze stem + layer1"}
    n1 = [rename[a] for a in h.axis]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=fs((COL1, 3.25), (3.3, 3.2)), gridspec_kw=dict(height_ratios=[8, 5]))
    _dot_rows(a1, n1, h.val_OA.values, h.kept.values, C_D, "Validation OA (%)")
    a1.set_xlim(76.5, 91.5)
    a1.set_title("(a) MMPC-Net settings: coordinate search", color=INK)
    hist = caps["history"]
    n2 = ["MMPC-Net + cosine (base)", "+ ICS", "+ ICS + PRPE", "+ ICS + CAPCL", "+ ICS + uncertainty lambda"]
    _dot_rows(a2, n2, [x["val_OA"] for x in hist], [x["kept"] for x in hist], C_G, "Validation OA (%)")
    a2.set_xlim(88.0, 91.6)
    a2.set_title("(b) CAPS components: forward selection", color=INK)
    fig.tight_layout(h_pad=0.9)
    save(fig, out, "fig_selection")


def fig_phase1(R, out):
    P = R[R.group == "P1"].copy().set_index("tag").loc[["P1a_paper_adam", "P1b_adam_bb0.1", "P1c_sgd_ref"]]
    names = ["Adam 1e-3, all layers (paper literal)", "Adam 1e-3, backbone LR x0.1", "SGD 0.01 + cosine (reference)"]
    fig, ax = plt.subplots(figsize=fs((COL1 + 0.4, 1.6), (4.6, 1.55)))
    y = np.arange(3)[::-1]
    for yi, (_, row) in zip(y, P.iterrows()):
        ax.plot([row.val_final, row.OA_final], [yi, yi], color=GRID, lw=1.6, zorder=1)
        ax.plot([row.val_final], [yi], "o", color=C_D, ms=5, mec="white", mew=0.6, zorder=3)
        ax.plot([row.OA_final], [yi], "s", color=C_COS, ms=5, mec="white", mew=0.6, zorder=3)
        ax.annotate(f"val {row.val_final:.1f} / test {row.OA_final:.1f}", (max(row.val_final, row.OA_final), yi),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=6.3, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=6.8)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlim(80, 104.5); ax.set_xlabel("OA (%) after 30 epochs, ResNet-50, UCM 50%")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", color=C_D, ls="none", label="validation OA"),
                        Line2D([], [], marker="s", color=C_COS, ls="none", label="test OA")],
               loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.6, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "fig_phase1")


def per_class_recall(path):
    cm = pd.read_csv(path, index_col=0)
    a = cm.values.astype(float)
    return pd.Series(np.diag(a) / a.sum(1), index=cm.index)


def fig_perclass(R, out, d="NWPU", r=0.1):
    D, G = sel(R, "D_mmpc_full", d, r), sel(R, "G_caps_full", d, r)
    rd = pd.concat([per_class_recall(p) for p in D.cm], axis=1).mean(1) * 100
    rg = pd.concat([per_class_recall(p) for p in G.cm], axis=1).mean(1) * 100
    diff = (rg - rd).sort_values()
    if SLIDE:   # slides: horizontal bars, only the 9 largest gains and every class that got worse (readable labels)
        sub = pd.concat([diff[diff < 0], diff.sort_values().tail(9)])
        fig, ax = plt.subplots(figsize=(5.2, 2.55))
        cols = [C_G if v > 0 else C_D for v in sub.values]
        ax.barh(range(len(sub)), sub.values, color=cols, height=0.7, zorder=3)
        ax.axvline(0, color=AXIS, lw=0.6)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([c.replace("_", " ") for c in sub.index], fontsize=7.2)
        for i, v in enumerate(sub.values):
            ax.annotate(f"{v:+.1f}", (v, i), xytext=(3 if v > 0 else -3, 0), textcoords="offset points",
                        ha="left" if v > 0 else "right", va="center", fontsize=6.6, color=INK2)
        ax.set_xlim(sub.min() - 2.2, sub.max() + 2.2)
        ax.set_xlabel("Recall change, CAPS-Net minus reproduced MMPC-Net (points)")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{label(d, r)}: classes that got worse and the 9 largest gains (mean of 3 seeds)", color=INK)
        fig.tight_layout()
        save(fig, out, "fig_perclass_nwpu10")
        return None
    fig, ax = plt.subplots(figsize=fs((COL2, 2.35), (5.6, 2.35)))
    cols = [C_G if v > 0 else C_D for v in diff.values]
    ax.bar(range(len(diff)), diff.values, color=cols, width=0.72, zorder=3)
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set_xticks(range(len(diff)))
    ax.set_xticklabels([c.replace("_", " ") for c in diff.index], rotation=70, ha="right", fontsize=5.6)
    ax.set_xlim(-0.7, len(diff) - 0.3)
    ax.set_ylabel("Recall change (points)")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Per-class recall of CAPS-Net minus reproduced MMPC-Net, {label(d, r)}, mean of 3 seeds", color=INK)
    fig.tight_layout()
    save(fig, out, "fig_perclass_nwpu10")
    return dict(n_classes=int(len(diff)), n_improved=int((diff > 0).sum()), n_worse=int((diff < 0).sum()),
                top_gain=diff.sort_values(ascending=False).head(5).round(2).to_dict(),
                top_loss=diff.head(5).round(2).to_dict(),
                lowest_recall_D=rd.sort_values().head(5).round(2).to_dict(),
                lowest_recall_G=rg.sort_values().head(5).round(2).to_dict())


def fig_losses(R, out, d="NWPU", r=0.1, seed=0):
    D, G = sel(R, "D_mmpc_full", d, r).loc[seed], sel(R, "G_caps_full", d, r).loc[seed]
    ld, lg = pd.read_csv(D.train_log), pd.read_csv(G.train_log)
    from matplotlib.lines import Line2D
    fig, (a1, a2) = plt.subplots(1, 2, figsize=fs((COL2, 2.25), (5.6, 2.3)))
    styles = ["-", "--", "-.", ":"]
    for s, ls in zip(range(1, 5), styles):
        a1.plot(ld.epoch + 1, ld[f"CE{s}"], color=C_D, ls=ls, lw=0.9)
        a1.plot(lg.epoch + 1, lg[f"CE{s}"], color=C_G, ls=ls, lw=0.9)
    a1.set_yscale("log"); a1.set_xlabel("Epoch"); a1.set_ylabel("Training CE loss (log scale)")
    a1.set_title("(a) Classification loss of each stage head", color=INK)
    for s, ls in zip(range(1, 4), styles):
        a2.plot(ld.epoch + 1, ld[f"CL{s}"], color=C_D, ls=ls, lw=0.9)
        a2.plot(lg.epoch + 1, lg[f"CL{s}"], color=C_G, ls=ls, lw=0.9)
    a2.set_xlabel("Epoch"); a2.set_ylabel("Training NT-Xent loss")
    a2.set_title("(b) Progressive contrastive loss of each stage pair", color=INK)
    for a in (a1, a2):
        a.set_xlim(0, 200)
    handles = [Line2D([], [], color=C_D, lw=1.4, label="MMPC-Net (reproduced)"),
               Line2D([], [], color=C_G, lw=1.4, label="CAPS-Net (ours)")] + \
              [Line2D([], [], color=MUTED, ls=ls, lw=1.0, label=f"stage {s}") for s, ls in zip(range(1, 5), styles)]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2)
    save(fig, out, "fig_losses_nwpu10_seed0")


def fig_views(idx, out, cls_name="baseballdiamond", which=7, seed=3):
    meta = json.load(open(idx["cache/UCM_224_meta.json"]))
    imgs = np.load(idx["cache/UCM_224_img.npy"], mmap_mode="r")
    ci = meta["classes"].index(cls_name)
    ids = [i for i, l in enumerate(meta["labels"]) if l == ci]
    img = np.asarray(imgs[ids[which]])
    rng = np.random.RandomState(seed)

    def shuffle(x, g):
        H = x.shape[0]; p = H // g
        tiles = [x[i * p:(i + 1) * p, j * p:(j + 1) * p] for i in range(g) for j in range(g)]
        order = rng.permutation(g * g)
        rows = [np.concatenate([tiles[order[i * g + j]] for j in range(g)], 1) for i in range(g)]
        return np.concatenate(rows, 0)

    views = [(shuffle(img, 8), "$P_1$: 8$\\times$8, stage 1"),
             (shuffle(img, 4), "$P_2$: 4$\\times$4, stage 2"),
             (shuffle(img, 2), "$P_3$: 2$\\times$2, stage 3"),
             (img, "$P_4$: intact, stage 4")]
    fig, axes = plt.subplots(1, 4, figsize=fs((COL1, 1.13), (4.8, 1.45)))
    for ax, (im, t) in zip(axes, views):
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(t, fontsize=5.6, color=INK, pad=2)
        g = {0: 8, 1: 4, 2: 2}.get(list(axes).index(ax))
        if g:
            for k in range(1, g):
                ax.axhline(k * 224 / g - 0.5, color="white", lw=0.5, alpha=0.9)
                ax.axvline(k * 224 / g - 0.5, color="white", lw=0.5, alpha=0.9)
    fig.tight_layout(w_pad=0.25)
    save(fig, out, "fig_views")
    return dict(image=meta["rel"][ids[which]])


def fig_confusion(R, out, d="AID", r=0.2):
    G = sel(R, "G_caps_full", d, r)
    mats = []
    for p in G.cm:
        cm = pd.read_csv(p, index_col=0)
        mats.append(cm.values / cm.values.sum(1, keepdims=True))
    M = np.mean(mats, 0) * 100
    classes = list(pd.read_csv(G.cm.iloc[0], index_col=0).index)
    fig, ax = plt.subplots(figsize=fs((COL1 + 0.3, COL1 + 0.1), (3.4, 3.2)))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=4.6); ax.set_yticklabels(classes, fontsize=4.6)
    ax.grid(False)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=6)
    cb.set_label("Row-normalised rate (%)", fontsize=6.5)
    ax.set_title(f"CAPS-Net confusion matrix, {label(d, r)} (mean of 3 seeds)", color=INK, fontsize=7)
    fig.tight_layout()
    save(fig, out, "fig_confusion_aid20")
    off = M.copy(); np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], classes[i], classes[j]) for i in range(len(classes)) for j in range(len(classes))),
                   reverse=True)[:6]
    return [dict(true=t, pred=p, rate=round(v, 2)) for v, t, p in pairs]


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="one or more MMPC_CAPS_v2 folders")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_style()
    idx = build_index(a.runs)
    R = load_runs(idx)
    print(f"loaded {len(R)} completed runs ({(R.status == 'FULL').sum()} FULL) from {len(a.runs)} folder(s); "
          f"GPUs: {sorted(R.gpu.unique())}")
    js = build_tables(R, a.out)
    fig_curves(R, a.out)
    fig_stages(R, a.out)
    fig_selection(idx, R, a.out)
    fig_phase1(R, a.out)
    js["per_class_nwpu10"] = fig_perclass(R, a.out)
    fig_losses(R, a.out)
    js["views_image"] = fig_views(idx, a.out)
    js["top_confusions_aid20_caps"] = fig_confusion(R, a.out)
    # second pass: the same figures sized for 4:3 Beamer slides (figures_slides/)
    global SLIDE
    SLIDE = True
    set_style(base=8.5)
    fig_curves(R, a.out); fig_stages(R, a.out); fig_selection(idx, R, a.out); fig_phase1(R, a.out)
    fig_perclass(R, a.out); fig_losses(R, a.out); fig_views(idx, a.out); fig_confusion(R, a.out)
    SLIDE = False
    with open(os.path.join(a.out, "stats.json"), "w") as fh:
        json.dump(js, fh, indent=2, default=float)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
