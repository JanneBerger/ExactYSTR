#!/usr/bin/env python3
"""
Sensitivity analysis on pedigree G01 with every male except the suspect
untyped.

Shows how the individual match probability P(i) of each untyped male
(grouped by generation, since all males of one generation are exchangeable
when nobody but the suspect is typed) and the probability that at least one
male matches, P(>=1) (i-MP), depend on

  (a) the mutation rate mu   (all 30 loci), and
  (b) the number of loci     (fixed mu).

Usage:
    python sensitivity_analysis.py [--pedigree Pedigrees/G01.csv]
                                   [--mu 0.01] [--two-step-frac 0.03]
                                   [--n-samples 100000] [--seed 42]
                                   [--out-dir .]
"""

from __future__ import annotations

import argparse
import copy
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from ystr_pedigree import (
    compute_at_least_one_match,
    compute_match_probs_fast,
    load_pedigree_from_csv,
)

MU_GRID = [0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05]
LOCI_GRID = [1, 2, 5, 10, 15, 20, 25, 30]


def make_untyped(males, loci):
    """Copy of *males* with everyone except the root (suspect) untyped."""
    root = next(m for m in males if m.father_id == -1)
    out = copy.deepcopy(males)
    for m in out:
        if m.male_id != root.male_id:
            for locus in loci:
                m.alleles[locus] = 0
    return out


def p_ind_by_generation(males, loci, mu, two_step_frac):
    """Combined P(i) (product over *loci*) averaged per generation."""
    combined: dict[int, float] = {}
    for locus in loci:
        probs, _ = compute_match_probs_fast(
            males, locus, mu * (1 - two_step_frac), mu2=mu * two_step_frac)
        for i, p in probs.items():
            combined[i] = combined.get(i, 1.0) * p
    by_gen: dict[int, list[float]] = {}
    for i, p in combined.items():
        by_gen.setdefault(males[i].generation, []).append(p)
    return {g: float(np.mean(v)) for g, v in sorted(by_gen.items())}


def p_at_least_one(males, loci, mu, two_step_frac, n_samples, seed):
    r = compute_at_least_one_match(
        males, loci, mu=mu, two_step_frac=two_step_frac,
        n_samples=n_samples, seed=seed)
    return r.i_mp, (r.se or 0.0)


def run_series(males, loci, xs, vary, mu, two_step_frac, n_samples, seed):
    ind, imp, imp_se = [], [], []
    for x in xs:
        m, ls = (x, loci) if vary == "mu" else (mu, loci[:x])
        ind.append(p_ind_by_generation(males, ls, m, two_step_frac))
        p, se = p_at_least_one(males, ls, m, two_step_frac, n_samples, seed)
        imp.append(p)
        imp_se.append(se)
        print(f"  {vary}={x:<7}  P(>=1)={p:.4f}  "
              + "  ".join(f"g{g}={v:.4f}" for g, v in ind[-1].items()))
    return ind, np.array(imp), np.array(imp_se)


def plot_panel(ax, xs, ind, imp, imp_se, xlabel, label, note, logx=False):
    gens = sorted(ind[0])
    # Deliberately not viridis, so the lines are not confused with the
    # P(i) heatmap colour scale or the salmon mismatch cells in figure_g01.py.
    cmap = plt.get_cmap("Blues")
    for k, g in enumerate(gens):
        ax.plot(xs, [d[g] for d in ind], "o-", ms=3.5, lw=1.2,
                color=cmap(0.35 + 0.65 * k / max(len(gens) - 1, 1)),
                label=f"P(i), generation {g}")
    ax.errorbar(xs, imp, yerr=1.96 * imp_se, fmt="s--", ms=4, lw=1.5,
                color="black", capsize=2, label="P($\\geq$1)")
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Match probability", fontsize=10)
    ax.tick_params(labelsize=9)
    ax.text(-0.18, 1.0, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="right")
    ax.text(0.97, 0.95, note, transform=ax.transAxes, fontsize=8,
            va="top", ha="right")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pedigree", default="Pedigrees/G01.csv")
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--two-step-frac", type=float, default=0.03)
    ap.add_argument("--n-samples", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    males, loci = load_pedigree_from_csv(args.pedigree)
    males = make_untyped(males, loci)

    print("Varying mu:")
    mu_res = run_series(males, loci, MU_GRID, "mu", args.mu,
                        args.two_step_frac, args.n_samples, args.seed)
    print("Varying number of loci:")
    lg = [L for L in LOCI_GRID if L <= len(loci)]
    loc_res = run_series(males, loci, lg, "loci", args.mu,
                         args.two_step_frac, args.n_samples, args.seed)

    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    fig.subplots_adjust(wspace=0.32, bottom=0.25, top=0.95)
    plot_panel(axes[0], MU_GRID, *mu_res,
               xlabel="Mutation rate  $\\mu$", label="a", logx=True,
               note=f"$n_{{loc}} = {len(loci)}$,  two-step frac $= {args.two_step_frac}$")
    plot_panel(axes[1], lg, *loc_res,
               xlabel="Number of loci  $n_{loc}$", label="b",
               note=f"$\\mu = {args.mu}$,  two-step frac $= {args.two_step_frac}$")

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)

    base = os.path.join(args.out_dir, "sensitivity_analysis")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{base}.{ext}", dpi=350, bbox_inches="tight")
        print(f"Figure saved: {base}.{ext}")


if __name__ == "__main__":
    main()
