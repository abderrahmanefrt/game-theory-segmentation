"""
Interface simple : une fonction par méthode, même signature pour toutes.

    labels = segment(image, K, method="nash", beta=1.0)

Méthodes : "otsu", "kmeans", "median_kmeans", "nash" (meilleure réponse,
stratégies pures) et "replicator" (stratégies mixtes).
"""

import numpy as np

from .baselines import class_statistics, kmeans_1d, median_kmeans, otsu
from .dynamics import best_response_dynamics, replicator_dynamics
from .game import PixelLabelingGame

METHODS = ("otsu", "kmeans", "median_kmeans", "nash", "replicator")


def estimate_parameters(image, K):
    """Estime (mu_k, sigma_k) de chaque classe.

    On fait une segmentation grossière (filtre médian + k-moyennes), puis on
    mesure la moyenne et l'écart-type de chaque classe sur l'image D'ORIGINE
    (non filtrée) : sigma_k contient donc bien le bruit et la texture réels.
    """
    rough = median_kmeans(image, K)
    return class_statistics(image, rough, K)


def build_game(image, K, beta):
    """Construit le jeu entre pixels à partir des paramètres estimés."""
    means, stds = estimate_parameters(image, K)
    return PixelLabelingGame(image, means, stds, beta=beta)


def segment(image, K, method="nash", beta=2.0, eta=1.0, return_info=False):
    info = {}
    if method == "otsu":
        labels = otsu(image, K)
    elif method == "kmeans":
        labels, _, _ = kmeans_1d(image, K)
    elif method == "median_kmeans":
        labels = median_kmeans(image, K)
    elif method == "nash":
        game = build_game(image, K, beta)
        labels, hist = best_response_dynamics(game, schedule="checkerboard")
        info = {"game": game, "history": hist, "is_nash": game.is_nash_equilibrium(labels)}
    elif method == "replicator":
        game = build_game(image, K, beta)
        labels, probs, hist = replicator_dynamics(game, eta=eta)
        info = {"game": game, "history": hist, "probs": probs}
    else:
        raise ValueError(f"méthode inconnue : {method} (choix : {METHODS})")
    labels = np.asarray(labels, dtype=int)
    return (labels, info) if return_info else labels
