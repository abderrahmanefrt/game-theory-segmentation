"""
Démonstration rapide : segmente une image bruitée avec toutes les méthodes.

    python demo.py                      # scène synthétique, K = 3, sigma = 0.2
    python demo.py --K 2 --sigma 0.5    # autre réglage
    python demo.py --image coins --K 2  # image réelle de scikit-image

Le résultat est enregistré dans demo_result.png.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gtseg import METHODS, scores, segment  # noqa: E402
from gtseg.data import real_image, synthetic_image  # noqa: E402
from gtseg.metrics import align_labels  # noqa: E402

NAMES = {"otsu": "Otsu", "kmeans": "K-moyennes", "median_kmeans": "Médian + K-moyennes",
         "nash": "Jeu : meilleure réponse", "replicator": "Jeu : réplicateur"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--K", type=int, default=3, help="nombre de classes")
    parser.add_argument("--sigma", type=float, default=0.2, help="bruit (scène synthétique)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta", type=float, default=2.0, help="force de l'interaction entre pixels")
    parser.add_argument("--image", default=None, help="nom d'une image de skimage.data (camera, coins, ...)")
    args = parser.parse_args()

    if args.image:
        img, truth = real_image(args.image), None
    else:
        img, truth = synthetic_image(args.K, args.sigma, args.seed)

    fig, axes = plt.subplots(1, len(METHODS) + 1, figsize=(3 * (len(METHODS) + 1), 3.2))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Image")
    for ax, m in zip(axes[1:], METHODS):
        labels = segment(img, args.K, m, beta=args.beta)
        title = NAMES[m]
        if truth is not None:
            s = scores(truth, labels, args.K)
            labels = align_labels(truth, labels, args.K)
            title += f"\nmIoU = {s['miou']:.3f}"
            print(f"{NAMES[m]:<26} mIoU = {s['miou']:.3f}   exactitude = {s['accuracy']:.3f}")
        ax.imshow(labels, cmap="viridis")
        ax.set_title(title, fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("demo_result.png", dpi=150)
    print("Figure enregistrée : demo_result.png")


if __name__ == "__main__":
    main()
