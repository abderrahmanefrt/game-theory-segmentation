"""
Estimation des paramètres des classes et méthodes de référence (sans théorie des jeux).

* kmeans_1d        : k-moyennes sur les intensités (initialisation déterministe
                     par quantiles, donc entièrement reproductible).
* otsu             : seuillage d'Otsu (multi-Otsu si K > 2).
* median_kmeans    : filtre médian puis k-moyennes (débruitage classique).
* class_statistics : moyenne et écart-type de chaque classe, mesurés sur
                     l'image d'origine à partir d'une segmentation grossière.
"""

import numpy as np
from scipy.ndimage import median_filter
from skimage.filters import threshold_multiotsu, threshold_otsu


def kmeans_1d(image, K, n_iter=100):
    """K-moyennes sur les niveaux de gris.

    Retourne (labels, means, stds), les classes étant triées par intensité
    croissante (classe 0 = la plus sombre).
    """
    x = np.asarray(image, dtype=float).ravel()
    means = np.quantile(x, (np.arange(K) + 0.5) / K)  # initialisation déterministe
    for _ in range(n_iter):
        assign = np.abs(x[:, None] - means[None, :]).argmin(axis=1)
        new = np.array([x[assign == k].mean() if np.any(assign == k) else means[k] for k in range(K)])
        if np.allclose(new, means):
            break
        means = new
    order = np.argsort(means)
    means = means[order]
    assign = np.abs(x[:, None] - means[None, :]).argmin(axis=1)
    stds = np.array([x[assign == k].std() if np.sum(assign == k) > 1 else x.std() for k in range(K)])
    return assign.reshape(np.shape(image)), means, stds


def otsu(image, K):
    """Seuillage d'Otsu (K = 2) ou multi-Otsu (K > 2)."""
    if K == 2:
        return (image > threshold_otsu(image)).astype(int)
    return np.digitize(image, threshold_multiotsu(image, classes=K))


def median_kmeans(image, K, size=5):
    """Filtre médian (fenêtre size x size) suivi des k-moyennes."""
    labels, _, _ = kmeans_1d(median_filter(image, size=size), K)
    return labels


def class_statistics(image, labels, K):
    """Moyenne et écart-type des intensités de l'image d'origine dans chaque classe."""
    means = np.array([image[labels == k].mean() for k in range(K)])
    stds = np.array([image[labels == k].std() for k in range(K)])
    return means, stds
