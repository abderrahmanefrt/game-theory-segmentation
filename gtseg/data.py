"""
Données d'expérience, toutes générées ou incluses dans scikit-image
(aucun téléchargement : les résultats sont reproductibles partout).

* Scènes synthétiques avec vérité terrain : formes géométriques, dont une
  barre fine de 3 pixels qui permet de voir quand le lissage devient excessif.
* Cheval (skimage.data.horse) : vraie silhouette, rendue en niveaux de gris
  puis bruitée -> évaluation quantitative sur une forme naturelle.
* Images réelles sans vérité terrain (camera, coins) : évaluation qualitative.
"""

import numpy as np
from skimage import data as skdata
from skimage.draw import disk, polygon, rectangle
from skimage.transform import resize

CLASS_MEANS = {2: (0.3, 0.7), 3: (0.2, 0.5, 0.8)}


def synthetic_labels(K, size=128):
    """Carte de vérité terrain d'une scène synthétique à K classes."""
    s = size / 128.0
    lab = np.zeros((size, size), dtype=int)

    def put(rr, cc, k):
        lab[rr, cc] = k

    put(*disk((int(42 * s), int(40 * s)), int(24 * s), shape=lab.shape), 1)
    put(*rectangle((int(72 * s), int(62 * s)), end=(int(112 * s), int(116 * s)), shape=lab.shape), K - 1)
    put(*polygon(np.array([100, 120, 80]) * s, np.array([12, 50, 50]) * s, shape=lab.shape), 1)
    put(*rectangle((int(14 * s), int(72 * s)), end=(int(16 * s), int(120 * s)), shape=lab.shape), K - 1)   # barre fine (3 px)
    put(*rectangle((int(30 * s), int(86 * s)), end=(int(37 * s), int(93 * s)), shape=lab.shape), 1)       # petit carré
    if K >= 3:
        put(*disk((int(92 * s), int(89 * s)), int(11 * s), shape=lab.shape), 1)  # disque dans le rectangle
    return lab


def thin_bar_mask(size=128):
    """Masque de la barre fine (3 pixels de haut) de la scène synthétique."""
    s = size / 128.0
    mask = np.zeros((size, size), dtype=bool)
    rr, cc = rectangle((int(14 * s), int(72 * s)), end=(int(16 * s), int(120 * s)), shape=mask.shape)
    mask[rr, cc] = True
    return mask


def render(labels, K, sigma, seed):
    """Image = intensité moyenne de la classe + bruit gaussien d'écart-type sigma."""
    rng = np.random.default_rng(seed)
    means = np.asarray(CLASS_MEANS[K])
    return means[labels] + rng.normal(0.0, sigma, labels.shape)


def synthetic_image(K, sigma, seed, size=128):
    labels = synthetic_labels(K, size)
    return render(labels, K, sigma, seed), labels


def horse_image(sigma, seed, scale=0.5):
    """Silhouette du cheval (classe 1) sur fond (classe 0), puis bruit gaussien."""
    mask = ~skdata.horse()  # True sur le cheval
    if scale != 1.0:
        mask = resize(mask.astype(float), (int(mask.shape[0] * scale), int(mask.shape[1] * scale)),
                      order=0, anti_aliasing=False) > 0.5
    labels = mask.astype(int)
    return render(labels, 2, sigma, seed), labels


def real_image(name, scale=0.5):
    """Image réelle de scikit-image normalisée dans [0, 1] (sans vérité terrain)."""
    img = getattr(skdata, name)().astype(float) / 255.0
    if scale != 1.0:
        img = resize(img, (int(img.shape[0] * scale), int(img.shape[1] * scale)), anti_aliasing=True)
    return img
