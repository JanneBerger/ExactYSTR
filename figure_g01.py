#!/usr/bin/env python3
"""
Combined figure for pedigree G01.

Top row: (a) P(i) per generation and P(>=1) against the mutation rate with
only the suspect typed (see sensitivity_analysis.py); (b) P(>=1) as the
pedigree is extended one generation further back in the original genealogy,
with only the suspect typed and with the typing of G01.

Bottom row (c, d): effect of typed relatives with matching or mismatching
profiles on P(i) of every untyped male and on P(>=1)
(see typed_scenarios.py). The top row shows the approximation (1-mu)^(xL),
with P(>=1) combined under independence.

Usage:
    python figure_g01.py [--pedigree Pedigrees/G01.csv] [--mu 0.01]
                         [--two-step-frac 0.03] [--n-samples 200000]
                         [--seed 42] [--out-dir .]
"""

from __future__ import annotations

import argparse
import csv
import copy
import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from sensitivity_analysis import (
    MU_GRID, make_untyped, plot_panel, run_series,
)
from typed_scenarios import SCENARIOS, SEPARATORS, build_scenario, evaluate, fmt
from ystr_pedigree import (
    compute_at_least_one_match, compute_match_probs_fast, load_pedigree_from_csv,
)

# Panel b: the pedigree is extended one generation further back in the
# original genealogy at each step (suspect's father and brothers, then the
# grandfather's line, then the great-grandfather's line).
EXTENSION_STEPS = [
    ("1-4", [1, 2, 3, 4]),
    ("+ 5, 6, 8-10", [5, 6, 8, 9, 10]),
    ("+ 7, 11-15", [7, 11, 12, 13, 14, 15]),
]


def extension_series(males, loci, mu, f, n_samples, seed):
    """P(>=1) for the growing sub-pedigrees in EXTENSION_STEPS."""
    ids, ns, out = set(), [], []
    for _, step in EXTENSION_STEPS:
        ids |= set(step)
        sub = [copy.deepcopy(m) for m in males if m.male_id in ids]
        r = compute_at_least_one_match(sub, loci, mu=mu, two_step_frac=f,
                                       n_samples=n_samples, seed=seed)
        ns.append(len(ids))
        out.append(r.i_mp)
    return ns, out


def write_extension_table(males, loci, mu, f, ns, p_untyped, p_typed, path):
    """P(i) of every male (typing of G01) for each extension step, as CSV."""
    gen = {m.male_id: m.generation for m in males}
    typed = {m.male_id for m in males if any(m.alleles.values())}
    cols, ids = [], set()
    for _, step in EXTENSION_STEPS:
        ids |= set(step)
        sub = [copy.deepcopy(m) for m in males if m.male_id in ids]
        comb = {}
        for locus in loci:
            probs, _ = compute_match_probs_fast(sub, locus, mu * (1 - f),
                                                mu2=mu * f)
            for i, p in probs.items():
                comb[sub[i].male_id] = comb.get(sub[i].male_id, 1.0) * p
        cols.append((set(ids), comb))
    header = ["male", "generation"] + [f"{lab} (n_tot={n})"
                                       for (lab, _), n in zip(EXTENSION_STEPS, ns)]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for m in sorted(gen):
            if gen[m] == 0:
                continue
            row = [m, gen[m]]
            for inc, comb in cols:
                row.append("" if m not in inc else
                           "typed" if m in typed else f"{comb[m]:.3g}")
            w.writerow(row)
        w.writerow(["P(>=1), typed as G01", ""] + [f"{p:.3f}" for p in p_typed])
        w.writerow(["P(>=1), only suspect typed", ""] + [f"{p:.3f}" for p in p_untyped])
    print(f"Table saved: {path}")


def panel_label(ax, text, x=-0.12):
    ax.text(x, 1.0, text, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="right")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pedigree", default="Pedigrees/G01.csv")
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--two-step-frac", type=float, default=0.03)
    ap.add_argument("--n-samples", type=int, default=200_000)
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
    print("Extending the pedigree:")
    ext_ns, ext_untyped = extension_series(untyped, loci, mu, f,
                                           args.n_samples, args.seed)
    _, ext_typed = extension_series(males, loci, mu, f,
                                    args.n_samples, args.seed)
    for n, a, b in zip(ext_ns, ext_untyped, ext_typed):
        print(f"  n_tot={n:<3} only suspect typed: {a:.4f}   typed as G01: {b:.4f}")
    write_extension_table(males, loci, mu, f, ext_ns, ext_untyped, ext_typed,
                          os.path.join(args.out_dir, "pedigree_extension.csv"))

    # ------------------------------------------------ scenarios (c, d)
    ids = [m.male_id for m in males if m.father_id != -1]
    gen = {m.male_id: m.generation for m in males}
    n_rows = len(SCENARIOS) + 1          # row 0: (1-mu)^(xL) approximation
    mat = np.full((n_rows, len(ids)), np.nan)
    approx = [(1 - mu) ** (gen[mid] * len(loci)) for mid in ids]
    mat[0] = approx
    imp = [np.nan]          # no P(>=1) shown for the approximation row
    imp_se = [0.0]
    print("Typed scenarios:")
    for s, (label, typed) in enumerate(SCENARIOS):
        comb, p1, se, _ = evaluate(build_scenario(males, loci, typed), loci,
                                   mu, f, args.n_samples, args.seed)
        for c, mid in enumerate(ids):
            if mid in comb:
                mat[s + 1, c] = comb[mid]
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
    bot_h = 2.4 + 0.36 * n_rows
    fig = plt.figure(figsize=(13, top_h + bot_h))
    top, bottom = fig.subfigures(2, 1, height_ratios=[top_h, bot_h], hspace=0.02)

    # top row
    ax_a, ax_b = top.subplots(1, 2, gridspec_kw={"wspace": 0.25})
    top.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.2)
    plot_panel(ax_a, MU_GRID, *mu_res, xlabel="Mutation rate  $\\mu$",
               label="", logx=True,
               note=f"$n_{{loc}} = {len(loci)}$,  two-step frac $= {f}$")
    ax_a.set_ylabel("Match probability  P(i), P($\\geq$1)", fontsize=10)
    ax_b.plot(ext_ns, ext_untyped, "s--", ms=5, lw=1.5, color="black",
              label="P($\\geq$1), only suspect typed")
    ax_b.plot(ext_ns, ext_typed, "D-", ms=5, lw=1.5, color="#b2182b",
              label="P($\\geq$1), males 2, 10, 12 typed (Table 3)")
    for n, a, b in zip(ext_ns, ext_untyped, ext_typed):
        ax_b.annotate(f"{a:.2f}", (n, a), textcoords="offset points",
                      xytext=(0, -13), ha="center", fontsize=8)
        ax_b.annotate(f"{b:.2f}", (n, b), textcoords="offset points",
                      xytext=(0, 7), ha="center", fontsize=8, color="#b2182b")
    ax_b.set_xticks(ext_ns)
    ax_b.set_xticklabels([f"{lab}\n($n_{{tot}}$ = {n})"
                          for (lab, _), n in zip(EXTENSION_STEPS, ext_ns)],
                         fontsize=9)
    ax_b.set_xlim(ext_ns[0] - 2, ext_ns[-1] + 2)
    ax_b.set_ylim(0, 1.02)
    ax_b.yaxis.set_minor_locator(plt.matplotlib.ticker.AutoMinorLocator())
    ax_b.tick_params(labelsize=9)
    ax_b.set_xlabel("Males included in the pedigree", fontsize=10)
    ax_b.set_ylabel("P($\\geq$1)", fontsize=10)
    ax_b.legend(loc="lower right", fontsize=8.5, frameon=False)
    ax_b.text(0.97, 0.2, f"$n_{{loc}} = {len(loci)}$,  $\\mu = {mu}$,  two-step frac $= {f}$",
              transform=ax_b.transAxes, fontsize=8, va="bottom", ha="right")
    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    h, l = ax_a.get_legend_handles_labels()
    ax_a.legend(h, l, loc="upper center", ncol=3, fontsize=9, frameon=False,
                bbox_to_anchor=(0.5, -0.13))

    # bottom row
    ax_c, ax_d = bottom.subplots(
        1, 2, gridspec_kw={"width_ratios": [len(ids), 3.2], "wspace": 0.04})
    bottom.subplots_adjust(left=0.19, right=0.98, top=1 - 0.45 / bot_h, bottom=1.5 / bot_h)

    norm = mcolors.LogNorm(vmin=1e-3, vmax=1)
    im = ax_c.imshow(np.clip(mat, 1e-3, 1), cmap="viridis", norm=norm,
                     aspect="auto")
    for s, typed in enumerate([{}] + [t for _, t in SCENARIOS]):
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
    ax_c.axhline(0.5, color="black", lw=2.5)
    for r in SEPARATORS:
        ax_c.axhline(r + 1.5, color="black", lw=2.5 if r == 0 else 1.2)
    ax_c.set_xticks(range(len(ids)))
    ax_c.set_xticklabels([f"{mid}\n(g{gen[mid]})" for mid in ids], fontsize=8.5)
    ax_c.set_yticks(range(n_rows))
    ax_c.set_yticklabels(["approximation $(1-\\mu)^{xL}$"]
                         + [lab for lab, _ in SCENARIOS], fontsize=9)
    ax_c.set_xlabel("Male (generation)", fontsize=10)
    ax_c.set_xticks(np.arange(-.5, len(ids)), minor=True)
    ax_c.set_yticks(np.arange(-.5, n_rows), minor=True)
    ax_c.grid(which="minor", color="white", lw=1)
    ax_c.tick_params(which="both", length=0, top=False, right=False)
    panel_label(ax_c, "c", x=-0.27)

    y = np.arange(n_rows)
    cmap = plt.get_cmap("viridis")
    ax_d.barh(y, imp,
              color=[cmap(norm(max(p, 1e-3))) if p == p else "none" for p in imp],
              edgecolor="black", lw=0.5, height=0.65)
    for yi, p in zip(y, imp):
        if p != p:          # NaN: approximation row, no bar
            continue
        inside = p >= 0.8
        lab = fmt(p)
        ax_d.text(p - 0.03 if inside else p + 0.04, yi, lab, va="center",
                  ha="right" if inside else "left",
                  color="white" if inside and p < 0.05 else "black",
                  fontsize=8.5)
    ax_d.set_ylim(n_rows - .5, -.5)
    ax_d.set_yticks([])
    ax_d.set_xlim(0, 1)
    ax_d.set_xlabel("P($\\geq$1)", fontsize=10)
    ax_d.set_xticks([])
    panel_label(ax_d, "d", x=-0.05)

    cb = bottom.colorbar(im, ax=[ax_c, ax_d], orientation="horizontal",
                         fraction=0.25 / bot_h, pad=0.9 / bot_h, aspect=60)
    cb.set_label("P(i) in c,  P($\\geq$1) in d  (log colour scale)", fontsize=9)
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
