"""
Expérience 1 — Choix de beta (force de l'interaction entre pixels).

beta est choisi sur des images de VALIDATION (graines 100 à 104), distinctes
des images de test de l'expérience 2 : on ne règle pas la méthode sur les
données qui servent à l'évaluer.

On mesure aussi l'effet de beta sur la barre fine (3 pixels de large) :
un beta trop grand lisse trop et efface les structures fines.
"""

import csv
import os

import numpy as np

from common import (BETA_GRID, COLORS, METHOD_LABELS, NOISE_LEVELS, RESULTS, VALIDATION_SEEDS,
                    plt, run_method, save_json, savefig)
from gtseg.data import synthetic_image, thin_bar_mask
from gtseg.metrics import align_labels

GAME_METHODS = ("nash", "replicator")


def main():
    rows = []
    for K in (2, 3):
        bar = thin_bar_mask()
        for sigma in NOISE_LEVELS[K]:
            for seed in VALIDATION_SEEDS:
                img, truth = synthetic_image(K, sigma, seed)
                for method in GAME_METHODS:
                    for beta in BETA_GRID:
                        labels, res = run_method(img, truth, K, method, beta)
                        aligned = align_labels(truth, labels, K)
                        rows.append({"K": K, "sigma": sigma, "seed": seed, "method": method, "beta": beta,
                                     "miou": res["miou"], "thin_bar_acc": float(np.mean(aligned[bar] == truth[bar]))})
        print(f"K={K} terminé")

    with open(os.path.join(RESULTS, "exp1_beta_validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # beta retenu (règle de parcimonie) : le PLUS PETIT beta dont le mIoU moyen de
    # validation est à moins de 0,005 du meilleur. Les courbes forment un plateau :
    # inutile de prendre une interaction plus forte que nécessaire.
    selected = {}
    for method in GAME_METHODS:
        means = np.array([np.mean([r["miou"] for r in rows if r["method"] == method and r["beta"] == b])
                          for b in BETA_GRID])
        selected[method] = BETA_GRID[int(np.argmax(means >= means.max() - 0.005))]
    save_json(selected, "beta_selected.json")
    print("beta retenu :", selected)

    # figure : mIoU et barre fine en fonction de beta
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, K in zip(axes[:2], (2, 3)):
        for method in GAME_METHODS:
            m = [np.mean([r["miou"] for r in rows if r["K"] == K and r["method"] == method and r["beta"] == b])
                 for b in BETA_GRID]
            ax.plot(BETA_GRID, m, "o-", color=COLORS[method], label=METHOD_LABELS[method])
        ax.set_title(f"Validation, K = {K} (moyenne sur les niveaux de bruit)")
        ax.set_xlabel(r"$\beta$ (force de l'interaction)")
        ax.set_ylabel("mIoU")
        ax.legend()
    ax = axes[2]
    for method in GAME_METHODS:
        m = [np.mean([r["thin_bar_acc"] for r in rows if r["method"] == method and r["beta"] == b])
             for b in BETA_GRID]
        ax.plot(BETA_GRID, m, "o-", color=COLORS[method], label=METHOD_LABELS[method])
    ax.set_title("Barre fine (3 px) : pixels bien classés")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel("exactitude sur la barre")
    ax.legend()
    savefig(fig, "exp1_beta.png")


if __name__ == "__main__":
    main()
