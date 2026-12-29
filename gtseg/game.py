"""
Modèle de théorie des jeux pour la segmentation d'images.

Le jeu G = (N, S, u) est défini ainsi :

* Joueurs N      : les pixels i de l'image (grille H x W).
* Stratégies S   : les K étiquettes possibles {0, ..., K-1} (identiques pour tous).
* Coût de i      : C_i(k, x_-i) = D_i(k) + beta * #{ j voisin de i : x_j != k }
                   (le gain est u_i = -C_i).

  - D_i(k) est le terme d'attache aux données : moins le logarithme de la
    vraisemblance gaussienne de l'intensité I_i si le pixel est de la classe k.
  - Le second terme pénalise le désaccord avec les 4 voisins (4-connexité).

Ce jeu est un *jeu de potentiel exact* (Monderer & Shapley, 1996) de potentiel

    Phi(x) = sum_i D_i(x_i) + beta * sum_{(i,j) voisins} 1[x_i != x_j],

c'est-à-dire l'énergie d'un champ de Markov de Potts. Quand un seul pixel
change de stratégie, la variation de son coût est exactement la variation
de Phi. Conséquences (démontrées dans le rapport) :

  1. il existe au moins un équilibre de Nash en stratégies pures ;
  2. les équilibres de Nash purs sont exactement les minima locaux de Phi
     pour des changements d'un seul pixel ;
  3. la dynamique de meilleure réponse asynchrone converge en un nombre
     fini d'étapes vers un équilibre de Nash.
"""

import numpy as np

EPS_STD = 1e-3


def shift_sum(field):
    """Somme, pour chaque pixel, des valeurs de ses 4 voisins.

    `field` a la forme (H, W) ou (H, W, K). Les pixels du bord ont moins de
    voisins : on ne fait pas de bouclage (pas de « tore »).
    """
    out = np.zeros_like(field, dtype=float)
    out[1:] += field[:-1]      # voisin du haut
    out[:-1] += field[1:]      # voisin du bas
    out[:, 1:] += field[:, :-1]  # voisin de gauche
    out[:, :-1] += field[:, 1:]  # voisin de droite
    return out


class PixelLabelingGame:
    """Jeu de segmentation entre pixels (jeu de potentiel de Potts).

    Paramètres
    ----------
    image : ndarray (H, W)
        Image en niveaux de gris (valeurs réelles, typiquement dans [0, 1]).
    means, stds : séquences de longueur K
        Moyenne et écart-type de l'intensité de chaque classe.
    weights : séquence de longueur K, optionnelle
        Proportion a priori de chaque classe (uniforme par défaut, ce qui
        est le réglage utilisé dans toutes les expériences).
    beta : float
        Force de l'interaction entre voisins (beta = 0 : joueurs indépendants).
    """

    def __init__(self, image, means, stds, beta=1.0, weights=None):
        self.image = np.asarray(image, dtype=float)
        self.means = np.asarray(means, dtype=float)
        self.stds = np.maximum(np.asarray(stds, dtype=float), EPS_STD)
        self.K = len(self.means)
        self.weights = (np.full(self.K, 1.0 / self.K) if weights is None
                        else np.asarray(weights, dtype=float))
        self.beta = float(beta)
        self.unary = self.data_cost()                       # (H, W, K)
        self.degree = shift_sum(np.ones(self.image.shape))  # nb de voisins (2, 3 ou 4)

    # ------------------------------------------------------------------ coûts
    def data_cost(self):
        """D_i(k) = (I_i - mu_k)^2 / (2 sigma_k^2) + log(sigma_k) - log(pi_k)."""
        diff = (self.image[..., None] - self.means) / self.stds
        return 0.5 * diff ** 2 + np.log(self.stds) - np.log(np.maximum(self.weights, 1e-12))

    def one_hot(self, labels):
        return (labels[..., None] == np.arange(self.K)).astype(float)

    def neighbor_counts(self, labels):
        """n_i(k) = nombre de voisins de i qui jouent la stratégie k."""
        return shift_sum(self.one_hot(labels))

    def costs(self, labels):
        """Coût C_i(k, x_-i) de chaque stratégie k pour chaque joueur i,
        les stratégies des autres joueurs étant fixées à `labels`."""
        n = self.neighbor_counts(labels)
        return self.unary + self.beta * (self.degree[..., None] - n)

    def expected_costs(self, probs):
        """Coût espéré quand les voisins jouent des stratégies mixtes `probs`
        (forme (H, W, K)) : D_i(k) + beta * sum_j (1 - p_j(k))."""
        n = shift_sum(probs)
        return self.unary + self.beta * (self.degree[..., None] - n)

    # -------------------------------------------------------------- potentiel
    def potential(self, labels):
        """Phi(x) = sum_i D_i(x_i) + beta * (nombre de paires voisines en désaccord)."""
        unary = np.take_along_axis(self.unary, labels[..., None], axis=-1).sum()
        disagreements = (labels[1:] != labels[:-1]).sum() + (labels[:, 1:] != labels[:, :-1]).sum()
        return float(unary + self.beta * disagreements)

    # ------------------------------------------------------------ équilibre
    def unhappy_players(self, labels, tol=1e-9):
        """Masque des joueurs qui gagneraient à changer seuls de stratégie."""
        c = self.costs(labels)
        current = np.take_along_axis(c, labels[..., None], axis=-1)[..., 0]
        return current > c.min(axis=-1) + tol

    def is_nash_equilibrium(self, labels, tol=1e-9):
        """Vrai si aucun pixel ne peut diminuer son coût en changeant seul."""
        return not self.unhappy_players(labels, tol).any()

    def independent_best_response(self):
        """Meilleure réponse de chaque joueur s'il ignorait ses voisins (beta = 0)."""
        return self.unary.argmin(axis=-1)
