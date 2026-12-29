"""
Mesures de qualité d'une segmentation par rapport à la vérité terrain.

Les numéros d'étiquettes d'une segmentation sont arbitraires (la classe 0
d'une méthode peut correspondre à la classe 2 de la vérité terrain). On
cherche donc d'abord la meilleure correspondance entre étiquettes avec
l'algorithme hongrois, puis on calcule :

* l'exactitude (pixel accuracy) ;
* le mIoU : moyenne sur les classes de |A ∩ B| / |A ∪ B| ;
* le score de Dice moyen : moyenne de 2|A ∩ B| / (|A| + |B|).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def confusion_matrix(truth, pred, K):
    idx = truth.ravel() * K + pred.ravel()
    return np.bincount(idx, minlength=K * K).reshape(K, K)


def align_labels(truth, pred, K):
    """Renomme les étiquettes de `pred` pour maximiser l'accord avec `truth`."""
    cm = confusion_matrix(truth, pred, K)
    rows, cols = linear_sum_assignment(-cm)
    mapping = np.zeros(K, dtype=int)
    mapping[cols] = rows
    return mapping[pred]


def scores(truth, pred, K):
    """Retourne un dictionnaire {accuracy, miou, dice} (étiquettes alignées)."""
    pred = align_labels(truth, pred, K)
    cm = confusion_matrix(truth, pred, K).astype(float)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {"accuracy": float(tp.sum() / cm.sum()), "miou": float(iou.mean()), "dice": float(dice.mean())}
