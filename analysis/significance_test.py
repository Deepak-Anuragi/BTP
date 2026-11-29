#!/usr/bin/env python3
"""
significance_test.py - paired statistical significance test of CAPS-Net vs MMPC-Net.

Data: the final-epoch overall accuracy (OA, fused prediction, Eq. 10) stored in
runs/main/<DATASET>_Tr<ratio>/<variant>__<hash>/seed<k>/summary.json, written by
MMPC_CAPS_v2.ipynb. Same seed => same train/test split (checked via split_md5),
so the runs are PAIRED.

Tests
  1. Per setting: two-sided paired t-test on the 3 per-seed differences
     d_k = OA(CAPS-Net, seed k) - OA(MMPC-Net, seed k), df = n - 1 = 2.
     t = mean(d) / (sd(d) / sqrt(n)); computed by hand AND with scipy (must agree).
     Holm-Bonferroni correction over the 6 settings.
  2. Pooled: exact two-sided Wilcoxon signed-rank test over all 18 pairs.
  3. Same tests for CAPS-Net vs the cosine-only control (isolates ICS).
H0: mean paired difference = 0.  alpha = 0.05.

Usage
  python significance_test.py --runs <MMPC_CAPS_v2 dir> [<more parts> ...]
"""
import argparse
import glob
import json
import math
import os

import numpy as np
from scipy import stats

SETTINGS = [("UCM", 0.5), ("UCM", 0.8), ("AID", 0.2), ("AID", 0.5), ("NWPU", 0.1), ("NWPU", 0.2)]
SEEDS = (0, 1, 2)
ALPHA = 0.05


def load(roots):
    """{(variant, dataset, ratio, seed): summary} for all FULL main runs."""
    out = {}
    for r in roots:
        for p in glob.glob(os.path.join(r, "runs", "main", "*", "*", "seed*", "summary.json")):
            s = json.load(open(p))
            if s.get("status") == "FULL":
                out[(s["variant"], s["dataset"], round(s["ratio"], 2), s["seed"])] = s
    return out


def paired(runs, a, b, d, r):
    """per-seed OA of variant a and b on setting (d, r); asserts identical splits."""
    xa, xb = [], []
    for k in SEEDS:
        sa, sb = runs[(a, d, r, k)], runs[(b, d, r, k)]
        assert sa["split_md5"] == sb["split_md5"], f"seed {k}: {a} and {b} used different splits"
        xa.append(sa["final"]["OA_eq10"]); xb.append(sb["final"]["OA_eq10"])
    return np.array(xa), np.array(xb)


def t_by_hand(diff):
    n = len(diff)
    m, sd = diff.mean(), diff.std(ddof=1)
    t = m / (sd / math.sqrt(n))
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return m, sd, t, p


def holm(p):
    p = np.asarray(p, float); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def compare(runs, a, b, title):
    print(f"\n=== {title}:  {a}  minus  {b}  (final-epoch OA, percentage points) ===")
    rows, alld = [], []
    for d, r in SETTINGS:
        xa, xb = paired(runs, a, b, d, r)
        diff = xa - xb
        m, sd, t, p = t_by_hand(diff)
        ref = stats.ttest_rel(xa, xb)                       # library check
        assert abs(ref.statistic - t) < 1e-9 and abs(ref.pvalue - p) < 1e-9
        rows.append((f"{d} {int(r * 100)}%", diff, m, sd, t, p)); alld += list(diff)
    padj = holm([row[5] for row in rows])
    print(f"{'setting':10s} {'per-seed diff':24s} {'mean':>7s} {'sd':>6s} {'t(2)':>7s} {'p':>7s} {'p_Holm':>7s}  sig")
    for (name, diff, m, sd, t, p), pa in zip(rows, padj):
        print(f"{name:10s} {', '.join(f'{x:+.2f}' for x in diff):24s} {m:+7.2f} {sd:6.2f} {t:7.2f} "
              f"{p:7.4f} {pa:7.4f}  {'yes' if pa < ALPHA else 'no'}")
    alld = np.array(alld)
    nz = alld[alld != 0]
    w = stats.wilcoxon(alld, alternative="two-sided", zero_method="wilcox",
                       method="exact" if len(nz) == len(alld) else "auto")
    print(f"pooled 18 pairs: mean {alld.mean():+.2f}; {int((alld > 0).sum())} positive, "
          f"{int((alld < 0).sum())} negative, {int((alld == 0).sum())} tied; "
          f"Wilcoxon W = {w.statistic:.0f}, p = {w.pvalue:.2e}  -> {'reject' if w.pvalue < ALPHA else 'keep'} H0")
    return rows, padj, alld, w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    runs = load(ap.parse_args().runs)
    print(f"loaded {len(runs)} FULL runs; alpha = {ALPHA}; H0: mean paired difference = 0")
    compare(runs, "G_caps_full", "D_mmpc_full", "CAPS-Net vs reproduced MMPC-Net")
    compare(runs, "G_caps_full", "D_cos", "CAPS-Net vs cosine-only control (effect of ICS)")


if __name__ == "__main__":
    main()
