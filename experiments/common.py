"""Outils communs aux expériences : chemins, protocole, statistiques, style des figures."""

import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gtseg import scores, segment  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
os.makedirs(FIGURES, exist_ok=True)

# ----------------------------------------------------------------- protocole
NOISE_LEVELS = {2: [0.20, 0.30, 0.40, 0.50, 0.60], 3: [0.10, 0.15, 0.20, 0.25, 0.30]}
VALIDATION_SEEDS = list(range(100, 105))   # pour choisir beta
TEST_SEEDS = list(range(0, 20))            # pour l'évaluation finale (jamais vus avant)
BETA_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]

METHOD_LABELS = {"otsu": "Otsu", "kmeans": "K-moyennes", "median_kmeans": "Médian + K-moyennes",
                 "nash": "Jeu — meilleure réponse", "replicator": "Jeu — réplicateur"}
COLORS = {"otsu": "#9E9E9E", "kmeans": "#6D6D6D", "median_kmeans": "#B07D2B",
          "nash": "#2E6B4F", "replicator": "#7A1E2C"}

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def run_method(image, truth, K, method, beta=2.0):
    """Segmente, mesure le temps et renvoie (labels, dictionnaire de scores)."""
    t0 = time.perf_counter()
    labels, info = segment(image, K, method, beta=beta, return_info=True)
    res = scores(truth, labels, K) if truth is not None else {}
    res["time_s"] = time.perf_counter() - t0
    if method == "nash":
        res["iterations"] = info["history"]["sweeps"]
        res["converged"] = info["history"]["converged"]
        res["is_nash"] = info["is_nash"]
    elif method == "replicator":
        res["iterations"] = info["history"]["iterations"]
        res["converged"] = info["history"]["converged"]
    return labels, res


def exact_wilcoxon(a, b):
    """Test de Wilcoxon apparié, calcul EXACT, bilatéral.

    Les différences nulles sont retirées (méthode de Wilcoxon). Avec n' paires
    non nulles, la plus petite p-valeur possible est 2^(1-n'). Retourne
    (n', nombre de paires où a > b, p).
    """
    d = np.asarray(a) - np.asarray(b)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 0, 0, 1.0
    p = wilcoxon(d, method="exact").pvalue if n <= 50 else wilcoxon(d).pvalue
    return n, int((d > 0).sum()), float(p)


def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, name), bbox_inches="tight")
    plt.close(fig)
