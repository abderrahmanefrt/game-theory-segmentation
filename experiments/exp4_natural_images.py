"""
Expérience 4 — Formes naturelles et images réelles.

a) Silhouette du cheval (skimage) bruitée : évaluation quantitative,
   5 niveaux de bruit x 20 images.
b) Images réelles « camera » (K = 3) et « coins » (K = 2), sans vérité
   terrain : comparaison visuelle.
"""

import numpy as np

from common import (COLORS, METHOD_LABELS, TEST_SEEDS, exact_wilcoxon, load_json, plt, run_method,
                    save_json, savefig)
from gtseg import segment
from gtseg.data import horse_image, real_image
from gtseg.metrics import align_labels

METHODS = ("otsu", "kmeans", "median_kmeans", "nash", "replicator")
HORSE_NOISE = [0.2, 0.3, 0.4, 0.5, 0.6]


def main():
    beta = load_json("beta_selected.json")

    # ---- a) cheval
    rows = []
    for sigma in HORSE_NOISE:
        for seed in TEST_SEEDS:
            img, truth = horse_image(sigma, seed)
            for m in METHODS:
                _, res = run_method(img, truth, 2, m, beta.get(m, 0.0))
                rows.append({"sigma": sigma, "seed": seed, "method": m, "miou": res["miou"]})
        print(f"cheval sigma={sigma} terminé")
    summary, tests = [], []
    for sigma in HORSE_NOISE:
        line = {"sigma": sigma}
        for m in METHODS:
            v = np.array([r["miou"] for r in rows if r["sigma"] == sigma and r["method"] == m])
            line[m] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
            line[m + "_mean"] = float(v.mean())
        summary.append(line)
        a = [r["miou"] for r in rows if r["sigma"] == sigma and r["method"] == "replicator"]
        b = [r["miou"] for r in rows if r["sigma"] == sigma and r["method"] == "median_kmeans"]
        n, wins, p = exact_wilcoxon(a, b)
        tests.append({"sigma": sigma, "A": "replicator", "B": "median_kmeans", "n_nonzero": n, "A_wins": wins,
                      "p_exact": p})
    save_json({"summary": summary, "tests": tests}, "exp4_horse_summary.json")

    fig = plt.figure(figsize=(15, 3.6))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.4, 1, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    for m in METHODS:
        mu = [np.mean([r["miou"] for r in rows if r["sigma"] == s and r["method"] == m]) for s in HORSE_NOISE]
        ax.plot(HORSE_NOISE, mu, "o-", color=COLORS[m], label=METHOD_LABELS[m], lw=2.2 if m == "replicator" else 1.4)
    ax.set_title("Cheval bruité (20 images par point)")
    ax.set_xlabel(r"$\sigma$")
    ax.set_ylabel("mIoU")
    ax.legend(fontsize=7)
    img, truth = horse_image(0.5, 0)
    panels = [("Image bruitée (σ = 0,5)", img, "gray")]
    for m in ("kmeans", "median_kmeans", "replicator"):
        lab, res = run_method(img, truth, 2, m, beta.get(m, 0.0))
        panels.append((f"{METHOD_LABELS[m]}\nmIoU = {res['miou']:.2f}", align_labels(truth, lab, 2), "gray"))
    for i, (title, im, cmap) in enumerate(panels):
        a = fig.add_subplot(gs[i + 1])
        a.imshow(im, cmap=cmap)
        a.set_title(title, fontsize=8.5)
        a.axis("off")
    savefig(fig, "exp4_horse.png")

    # ---- b) images réelles
    cases = [("camera", 3), ("coins", 2)]
    fig, axes = plt.subplots(len(cases), 4, figsize=(13, 6.6))
    for row, (name, K) in enumerate(cases):
        img = real_image(name)
        panels = [(f"« {name} » (K = {K})", img, "gray")]
        for m in ("kmeans", "median_kmeans", "replicator"):
            panels.append((METHOD_LABELS[m], segment(img, K, m, beta=beta.get(m, 0.0)), "viridis"))
        for ax, (title, im, cmap) in zip(axes[row], panels):
            ax.imshow(im, cmap=cmap)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    savefig(fig, "exp4_real_images.png")


if __name__ == "__main__":
    main()
