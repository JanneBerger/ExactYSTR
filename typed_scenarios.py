#!/usr/bin/env python3
"""
How typing relatives changes the match probabilities in pedigree G01.

Starting from G01 with only the suspect typed, a series of scenarios adds
typed males whose profiles either fully match the suspect or differ from
him at one or more loci (a one-step difference, allele 10 -> 11). For every
scenario the individual match probability P(ind) of each untyped male
(product over all loci) and the probability that at least one untyped male
matches, P(>=1), are computed and shown as a heatmap plus a bar chart.

Usage:
    python typed_scenarios.py [--pedigree Pedigrees/G01.csv] [--mu 0.01]
                              [--two-step-frac 0.03] [--n-samples 100000]
                              [--seed 42] [--out-dir .]
"""

from __future__ import annotations

import argparse
import copy
import csv
import os

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

from ystr_pedigree import (
    compute_at_least_one_match,
    compute_match_probs_fast,
    load_pedigree_from_csv,
)

# Each scenario: label -> {male_id: number of mismatching loci (0 = full match)}
SCENARIOS: list[tuple[str, dict[int, int]]] = [
    ("all untyped (reference)",          {}),
    # one typed male
    ("2 match",                          {2: 0}),
    ("2 mismatch",                       {2: 1}),
    ("5 match",                          {5: 0}),
    ("5 mismatch",                       {5: 1}),
    ("7 match",                          {7: 0}),
    ("7 mismatch",                       {7: 1}),
    ("10 match",                         {10: 0}),
    ("10 mismatch",                      {10: 1}),
    ("10 mismatch (2 loci)",             {10: 2}),
    ("14 match",                         {14: 0}),
    ("14 mismatch",                      {14: 1}),
    # two typed males
    ("3 match, 4 mismatch",              {3: 0, 4: 1}),
    ("8 & 9 match",                      {8: 0, 9: 0}),
    ("10 & 14 match",                    {10: 0, 14: 0}),
    ("10 mismatch, 14 match",            {10: 1, 14: 0}),
    ("6 mismatch, 11 match",             {6: 1, 11: 0}),
    # three or more typed males
    ("2, 10, 12 match",                  {2: 0, 10: 0, 12: 0}),
    ("2 match, 10 & 12 mismatch",        {2: 0, 10: 1, 12: 1}),
    ("2 mismatch, 10 & 12 match",        {2: 1, 10: 0, 12: 0}),
    ("5, 6, 7 match",                    {5: 0, 6: 0, 7: 0}),
    ("all leaves match",                 {3: 0, 4: 0, 8: 0, 9: 0, 10: 0,
                                          13: 0, 14: 0, 15: 0}),
    ("all leaves match, 14 mismatch",    {3: 0, 4: 0, 8: 0, 9: 0, 10: 0,
                                          13: 0, 14: 1, 15: 0}),
]

# Rows after which a group separator is drawn in the heatmap
# (reference | one typed | two typed | three or more typed).
SEPARATORS = [0, 11, 16]


def build_scenario(males, loci, typed: dict[int, int]):
    """Everyone untyped except the suspect and the males in *typed*.

    A typed male carries the suspect's allele at every locus except the
    first *k* loci, where he carries the suspect's allele + 1.
    """
    root = next(m for m in males if m.father_id == -1)
    out = copy.deepcopy(males)
    for m in out:
        if m.male_id == root.male_id:
            continue
        if m.male_id in typed:
            k = typed[m.male_id]
            for j, locus in enumerate(loci):
                m.alleles[locus] = root.alleles[locus] + (1 if j < k else 0)
        else:
            for locus in loci:
                m.alleles[locus] = 0
    return out


def evaluate(males, loci, mu, f, n_samples, seed):
    combined: dict[int, float] = {}
    for locus in loci:
        probs, _ = compute_match_probs_fast(males, locus, mu * (1 - f), mu2=mu * f)
        for i, p in probs.items():
            combined[males[i].male_id] = combined.get(males[i].male_id, 1.0) * p
    r = compute_at_least_one_match(males, loci, mu=mu, two_step_frac=f,
                                   n_samples=n_samples, seed=seed)
    return combined, r.i_mp, (r.se or 0.0), r.used_fallback


def fmt(p: float) -> str:
    if p >= 0.0095:
        return f"{p:.2f}"
    if p == 0:
        return "0"
    return f"{p:.0e}".replace("e-0", "e-")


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
    ids = [m.male_id for m in males if m.father_id != -1]
    gen = {m.male_id: m.generation for m in males}

    mat = np.full((len(SCENARIOS), len(ids)), np.nan)
    imp, imp_se = [], []
    rows = []
    for s, (label, typed) in enumerate(SCENARIOS):
        ms = build_scenario(males, loci, typed)
        comb, p1, se, fb = evaluate(ms, loci, args.mu, args.two_step_frac,
                                    args.n_samples, args.seed)
        for c, mid in enumerate(ids):
            if mid in comb:
                mat[s, c] = comb[mid]
        imp.append(p1)
        imp_se.append(se)
        print(f"{label:<28} P(>=1)={p1:.4f}{' (approx)' if fb else ''}  "
              + "  ".join(f"{mid}:{fmt(comb[mid])}" for mid in ids if mid in comb))
        rows.append({"scenario": label, "P_at_least_one": p1, "se": se,
                     **{f"male_{mid}": comb.get(mid, "typed") for mid in ids}})

    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir, "typed_scenarios")
    with open(f"{base}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------------------------------------------------------------- figure
    plt.rcParams.update({"font.family": "serif", "font.size": 10,
                         "axes.linewidth": 0.8})
    fig, (ax, axb) = plt.subplots(
        1, 2, figsize=(13, 0.48 * len(SCENARIOS) + 2.0),
        gridspec_kw={"width_ratios": [len(ids), 3.2], "wspace": 0.04})

    floor = 1e-3
    cmap = plt.get_cmap("viridis").copy()
    norm = mcolors.LogNorm(vmin=floor, vmax=1)
    im = ax.imshow(np.clip(mat, floor, 1), cmap=cmap, norm=norm, aspect="auto")

    for s, (_, typed) in enumerate(SCENARIOS):
        for c, mid in enumerate(ids):
            if mid in typed:
                k = typed[mid]
                ax.add_patch(plt.Rectangle((c - .5, s - .5), 1, 1,
                                           facecolor="#d9d9d9" if k == 0 else "#f4a582",
                                           edgecolor="white", lw=1))
                ax.text(c, s, "=" if k == 0 else f"≠{k}", ha="center",
                        va="center", fontsize=9, fontweight="bold")
            else:
                v = mat[s, c]
                ax.text(c, s, fmt(v), ha="center", va="center", fontsize=7.5,
                        color="white" if v < 0.05 else "black")

    for r in SEPARATORS:
        ax.axhline(r + 0.5, color="black", lw=2.5 if r == 0 else 1.2)
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([f"{mid}\n(g{gen[mid]})" for mid in ids], fontsize=8.5)
    ax.set_yticks(range(len(SCENARIOS)))
    ax.set_yticklabels([lab for lab, _ in SCENARIOS], fontsize=9)
    ax.set_xlabel("Male (generation)", fontsize=10)
    ax.set_title("P(ind), product over all loci", fontsize=10)
    ax.set_xticks(np.arange(-.5, len(ids)), minor=True)
    ax.set_yticks(np.arange(-.5, len(SCENARIOS)), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)

    y = np.arange(len(SCENARIOS))
    axb.barh(y, imp, xerr=1.96 * np.array(imp_se), color="#4d4d4d",
             height=0.65, capsize=2)
    for yi, p in zip(y, imp):
        axb.text(p + 0.04 if p < 0.8 else p - 0.03, yi, fmt(p), va="center",
                 ha="left" if p < 0.8 else "right",
                 color="black" if p < 0.8 else "white", fontsize=8.5)
    axb.set_ylim(len(SCENARIOS) - .5, -.5)
    axb.set_yticks([])
    axb.set_xlim(0, 1)
    axb.set_title("P($\\geq$1)", fontsize=10)
    axb.set_xlabel("Probability", fontsize=10)

    cb = fig.colorbar(im, ax=[ax, axb], orientation="horizontal",
                      fraction=0.04, pad=0.16, aspect=50)
    cb.set_label("P(ind)  (log scale)", fontsize=9)
    fig.text(0.01, 0.01,
             f"$\\mu = {args.mu}$, two-step frac $= {args.two_step_frac}$, "
             f"{len(loci)} loci.  Grey '=' typed, matching;  red '≠k' typed, "
             f"one-step mismatch at k loci (k = 1 unless stated).",
             fontsize=8)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{base}.{ext}", dpi=300, bbox_inches="tight")
        print(f"Figure saved: {base}.{ext}")


if __name__ == "__main__":
    main()
