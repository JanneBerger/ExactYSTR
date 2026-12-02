#!/usr/bin/env python3
"""
Combined figure for pedigree G01.

Top row (a, b): sensitivity analysis with only the suspect typed. P(ind) per
generation and P(>=1) against the mutation rate and the number of loci
(see sensitivity_analysis.py).

Bottom row (c, d): effect of typed relatives with matching or mismatching
profiles on P(ind) of every untyped male and on P(>=1)
(see typed_scenarios.py).

Usage:
    python figure_g01.py [--pedigree Pedigrees/G01.csv] [--mu 0.01]
                         [--two-step-frac 0.03] [--n-samples 100000]
                         [--seed 42] [--out-dir .]
"""

from __future__ import annotations

import argparse
import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from sensitivity_analysis import (
    LOCI_GRID, MU_GRID, make_untyped, plot_panel, run_series,
)
from typed_scenarios import SCENARIOS, SEPARATORS, build_scenario, evaluate, fmt
from ystr_pedigree import load_pedigree_from_csv


def panel_label(ax, text, x=-0.12):
    ax.text(x, 1.0, text, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="right")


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
    mu, f = args.mu, args.two_step_frac

    males, loci = load_pedigree_from_csv(args.pedigree)

    # ------------------------------------------------ sensitivity (a, b)
    untyped = make_untyped(males, loci)
    print("Varying mu:")
    mu_res = run_series(untyped, loci, MU_GRID, "mu", mu, f,
                        args.n_samples, args.seed)
    print("Varying number of loci:")
    lg = [L for L in LOCI_GRID if L <= len(loci)]
    loc_res = run_series(untyped, loci, lg, "loci", mu, f,
                         args.n_samples, args.seed)

    # ------------------------------------------------ scenarios (c, d)
    ids = [m.male_id for m in males if m.father_id != -1]
    gen = {m.male_id: m.generation for m in males}
    mat = np.full((len(SCENARIOS), len(ids)), np.nan)
    imp, imp_se = [], []
    print("Typed scenarios:")
    for s, (label, typed) in enumerate(SCENARIOS):
        comb, p1, se, _ = evaluate(build_scenario(males, loci, typed), loci,
                                   mu, f, args.n_samples, args.seed)
        for c, mid in enumerate(ids):
            if mid in comb:
                mat[s, c] = comb[mid]
        imp.append(p1)
        imp_se.append(se)
        print(f"  {label:<28} P(>=1)={p1:.4f}")

    # ------------------------------------------------ figure
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
    })
    top_h = 5.4
    bot_h = 2.4 + 0.36 * len(SCENARIOS)
    fig = plt.figure(figsize=(13, top_h + bot_h))
    top, bottom = fig.subfigures(2, 1, height_ratios=[top_h, bot_h], hspace=0.02)

    # top row
    ax_a, ax_b = top.subplots(1, 2, gridspec_kw={"wspace": 0.25})
    top.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.2)
    plot_panel(ax_a, MU_GRID, *mu_res, xlabel="Mutation rate  $\\mu$",
               label="", logx=True,
               note=f"$n_{{loc}} = {len(loci)}$,  two-step frac $= {f}$")
    plot_panel(ax_b, lg, *loc_res, xlabel="Number of loci  $n_{loc}$",
               label="", note=f"$\\mu = {mu}$,  two-step frac $= {f}$")
    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    h, l = ax_a.get_legend_handles_labels()
    top.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.0))

    # bottom row
    ax_c, ax_d = bottom.subplots(
        1, 2, gridspec_kw={"width_ratios": [len(ids), 3.2], "wspace": 0.04})
    bottom.subplots_adjust(left=0.19, right=0.98, top=1 - 0.45 / bot_h, bottom=1.5 / bot_h)

    norm = mcolors.LogNorm(vmin=1e-3, vmax=1)
    im = ax_c.imshow(np.clip(mat, 1e-3, 1), cmap="viridis", norm=norm,
                     aspect="auto")
    for s, (_, typed) in enumerate(SCENARIOS):
        for c, mid in enumerate(ids):
            if mid in typed:
                k = typed[mid]
                ax_c.add_patch(plt.Rectangle(
                    (c - .5, s - .5), 1, 1, edgecolor="white", lw=1,
                    facecolor="#d9d9d9" if k == 0 else "#f4a582"))
                ax_c.text(c, s, "=" if k == 0 else f"≠{k}", ha="center",
                          va="center", fontsize=9, fontweight="bold")
            else:
                v = mat[s, c]
                ax_c.text(c, s, fmt(v), ha="center", va="center",
                          fontsize=7.5, color="white" if v < 0.05 else "black")
    for r in SEPARATORS:
        ax_c.axhline(r + 0.5, color="black", lw=2.5 if r == 0 else 1.2)
    ax_c.set_xticks(range(len(ids)))
    ax_c.set_xticklabels([f"{mid}\n(g{gen[mid]})" for mid in ids], fontsize=8.5)
    ax_c.set_yticks(range(len(SCENARIOS)))
    ax_c.set_yticklabels([lab for lab, _ in SCENARIOS], fontsize=9)
    ax_c.set_xlabel("Male (generation)", fontsize=10)
    ax_c.set_xticks(np.arange(-.5, len(ids)), minor=True)
    ax_c.set_yticks(np.arange(-.5, len(SCENARIOS)), minor=True)
    ax_c.grid(which="minor", color="white", lw=1)
    ax_c.tick_params(which="both", length=0, top=False, right=False)
    panel_label(ax_c, "c", x=-0.27)

    y = np.arange(len(SCENARIOS))
    cmap = plt.get_cmap("viridis")
    ax_d.barh(y, imp, xerr=1.96 * np.array(imp_se),
              color=[cmap(norm(max(p, 1e-3))) for p in imp],
              edgecolor="black", lw=0.5, height=0.65, capsize=2)
    for yi, p in zip(y, imp):
        inside = p >= 0.8
        ax_d.text(p - 0.03 if inside else p + 0.04, yi, fmt(p), va="center",
                  ha="right" if inside else "left",
                  color="white" if inside and p < 0.05 else "black",
                  fontsize=8.5)
    ax_d.set_ylim(len(SCENARIOS) - .5, -.5)
    ax_d.set_yticks([])
    ax_d.set_xlim(0, 1)
    ax_d.set_xlabel("P($\\geq$1)", fontsize=10)
    ax_d.tick_params(top=False)
    panel_label(ax_d, "d", x=-0.05)

    cb = bottom.colorbar(im, ax=[ax_c, ax_d], orientation="horizontal",
                         fraction=0.25 / bot_h, pad=0.9 / bot_h, aspect=60)
    cb.set_label("P(ind) in c,  P($\\geq$1) in d  (log colour scale)", fontsize=9)
    from matplotlib.patches import Patch
    bottom.legend(
        handles=[Patch(facecolor="#d9d9d9", edgecolor="white",
                       label="typed, matching ('=')"),
                 Patch(facecolor="#f4a582", edgecolor="white",
                       label="typed, one-step mismatch at k loci ('≠k', k = 1 unless stated)")],
        loc="lower center", bbox_to_anchor=(0.58, 1 - 0.45 / bot_h), ncol=2, fontsize=9,
        frameon=False)

    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir, "figure_g01")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{base}.{ext}", dpi=300, bbox_inches="tight")
        print(f"Figure saved: {base}.{ext}")


if __name__ == "__main__":
    main()
