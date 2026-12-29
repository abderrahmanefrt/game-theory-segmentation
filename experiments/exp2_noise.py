"""
Expérience 2 — Robustesse au bruit (évaluation principale).

Scènes synthétiques à K = 2 et K = 3 classes, 5 niveaux de bruit, 20 images
de test par niveau (graines 0 à 19). Toutes les méthodes voient exactement
les mêmes images (comparaison appariée). beta vient de l'expérience 1.
"""

import csv
import os

import numpy as np

from common import (COLORS, METHOD_LABELS, NOISE_LEVELS, RESULTS, TEST_SEEDS, exact_wilcoxon,
                    load_json, plt, run_method, save_json, savefig)
from gtseg.data import synthetic_image
from gtseg.metrics import align_labels

METHODS = ("otsu", "kmeans", "median_kmeans", "nash", "replicator")
COMPARISONS = [("replicator", "median_kmeans"), ("replicator", "nash"), ("nash", "kmeans")]


def main():
    beta = load_json("beta_selected.json")
    rows = []
    for K in (2, 3):
        for sigma in NOISE_LEVELS[K]:
            for seed in TEST_SEEDS:
                img, truth = synthetic_image(K, sigma, seed)
                for method in METHODS:
                    _, res = run_method(img, truth, K, method, beta.get(method, 0.0))
                    rows.append({"K": K, "sigma": sigma, "seed": seed, "method": method, **res})
            print(f"K={K} sigma={sigma} terminé")

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RESULTS, "exp2_noise_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---- tableau résumé (moyenne ± écart-type du mIoU) et tests appariés
    summary, tests = [], []
    for K in (2, 3):
        for sigma in NOISE_LEVELS[K]:
            sel = {m: [r for r in rows if r["K"] == K and r["sigma"] == sigma and r["method"] == m] for m in METHODS}
            line = {"K": K, "sigma": sigma}
            for m in METHODS:
                v = np.array([r["miou"] for r in sel[m]])
                line[m] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
                line[m + "_mean"] = float(v.mean())
            summary.append(line)
            for a, b in COMPARISONS:
                n, wins, p = exact_wilcoxon([r["miou"] for r in sel[a]], [r["miou"] for r in sel[b]])
                tests.append({"K": K, "sigma": sigma, "A": a, "B": b, "n_nonzero": n, "A_wins": wins, "p_exact": p})
    save_json({"summary": summary, "tests": tests, "beta": beta}, "exp2_summary.json")

    conv = {}
    for m in ("nash", "replicator"):
        sel = [r for r in rows if r["method"] == m]
        conv[m] = {"converged_rate": float(np.mean([r["converged"] for r in sel])),
                   "iterations_mean": float(np.mean([r["iterations"] for r in sel])),
                   "time_mean_s": float(np.mean([r["time_s"] for r in sel]))}
        if m == "nash":
            conv[m]["nash_rate"] = float(np.mean([r["is_nash"] for r in sel]))
    for m in ("otsu", "kmeans", "median_kmeans"):
        conv[m] = {"time_mean_s": float(np.mean([r["time_s"] for r in rows if r["method"] == m]))}
    save_json(conv, "exp2_convergence_runtime.json")

    # ---- figure : mIoU en fonction du bruit
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, K in zip(axes, (2, 3)):
        for m in METHODS:
            mu = [np.mean([r["miou"] for r in rows if r["K"] == K and r["sigma"] == s and r["method"] == m])
                  for s in NOISE_LEVELS[K]]
            sd = [np.std([r["miou"] for r in rows if r["K"] == K and r["sigma"] == s and r["method"] == m], ddof=1)
                  for s in NOISE_LEVELS[K]]
            ax.errorbar(NOISE_LEVELS[K], mu, yerr=sd, marker="o", capsize=3, color=COLORS[m], label=METHOD_LABELS[m],
                        lw=2.2 if m == "replicator" else 1.4)
        ax.set_title(f"Scène synthétique, K = {K} (20 images par point)")
        ax.set_xlabel(r"écart-type du bruit $\sigma$")
        ax.set_ylabel("mIoU")
    axes[0].legend(fontsize=8)
    savefig(fig, "exp2_noise_curves.png")

    # ---- figure qualitative
    examples = [(2, 0.40), (3, 0.20)]
    fig, axes = plt.subplots(len(examples), 7, figsize=(16, 5))
    for row, (K, sigma) in enumerate(examples):
        img, truth = synthetic_image(K, sigma, seed=0)
        panels = [("Image bruitée", img, "gray"), ("Vérité terrain", truth, "viridis")]
        for m in METHODS:
            labels, res = run_method(img, truth, K, m, beta.get(m, 0.0))
            panels.append((f"{METHOD_LABELS[m]}\nmIoU = {res['miou']:.2f}", align_labels(truth, labels, K), "viridis"))
        for ax, (title, im, cmap) in zip(axes[row], panels):
            ax.imshow(im, cmap=cmap, vmin=None if cmap == "gray" else 0, vmax=None if cmap == "gray" else K - 1)
            ax.set_title(title, fontsize=8.5)
            ax.axis("off")
        axes[row, 0].text(-12, 64, f"K={K}\nσ={sigma}", fontsize=9, ha="right", va="center")
    savefig(fig, "exp2_qualitative.png")


if __name__ == "__main__":
    main()
