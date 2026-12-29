"""
Dynamiques de jeu qui mènent à un équilibre.

1. Meilleure réponse (stratégies pures)
   Chaque joueur adopte l'étiquette qui minimise son coût, les autres étant fixés.

   * schedule="checkerboard" : mise à jour en damier. Dans la 4-connexité, deux
     pixels de même couleur ne sont jamais voisins : les mettre à jour en même
     temps revient exactement à les mettre à jour l'un après l'autre. On garde
     donc la garantie de la dynamique asynchrone (le potentiel diminue
     strictement à chaque changement) tout en vectorisant le calcul.
   * schedule="synchronous" : tous les pixels changent en même temps. Cette
     variante n'a AUCUNE garantie : elle peut osciller (cycle de longueur 2).
     Elle sert de contre-exemple dans les expériences.

2. Dynamique du réplicateur (stratégies mixtes)
   Chaque joueur i garde une distribution p_i sur les K étiquettes, mise à jour
   par la version exponentielle de l'équation du réplicateur :

       p_i(k) <- p_i(k) * exp(-eta * C_i(k)) / Z_i

   où C_i(k) est le coût espéré face aux stratégies mixtes des voisins.
   Au premier ordre en eta, on retrouve l'équation de Taylor & Jonker :
       p_i(k) <- p_i(k) + eta * p_i(k) * (u_i(k) - u_i_moyen).
"""

import numpy as np

TOL = 1e-9


def _checkerboard(shape):
    rows, cols = np.indices(shape)
    return (rows + cols) % 2


def best_response_dynamics(game, init_labels=None, max_sweeps=200, schedule="checkerboard"):
    """Dynamique de meilleure réponse.

    Un joueur ne change que s'il améliore STRICTEMENT son coût (en cas
    d'égalité il garde sa stratégie), ce qui garantit l'arrêt.

    Retourne (labels, history) où history contient, pour chaque balayage,
    le potentiel, le nombre de joueurs qui ont changé, et l'indicateur
    d'oscillation pour la version synchrone.
    """
    labels = game.independent_best_response() if init_labels is None else init_labels.copy()
    history = {"potential": [game.potential(labels)], "changes": [],
               "converged": False, "oscillating": False, "sweeps": 0}
    colors = _checkerboard(labels.shape)
    previous = None

    for sweep in range(1, max_sweeps + 1):
        changed = 0
        if schedule == "checkerboard":
            for color in (0, 1):
                c = game.costs(labels)
                best = c.argmin(axis=-1)
                current = np.take_along_axis(c, labels[..., None], axis=-1)[..., 0]
                move = (colors == color) & (c.min(axis=-1) < current - TOL)
                labels[move] = best[move]
                changed += int(move.sum())
        elif schedule == "synchronous":
            c = game.costs(labels)
            best = c.argmin(axis=-1)
            current = np.take_along_axis(c, labels[..., None], axis=-1)[..., 0]
            move = c.min(axis=-1) < current - TOL
            before = labels.copy()
            labels[move] = best[move]
            changed = int(move.sum())
            if previous is not None and changed > 0 and np.array_equal(labels, previous):
                history["oscillating"] = True
            previous = before
        else:
            raise ValueError(f"schedule inconnu : {schedule}")

        history["potential"].append(game.potential(labels))
        history["changes"].append(changed)
        history["sweeps"] = sweep
        if changed == 0:
            history["converged"] = True
            break
    return labels, history


def replicator_dynamics(game, eta=1.0, max_iter=500, tol=1e-3, init_probs=None):
    """Dynamique du réplicateur (version exponentielle) en stratégies mixtes.

    Initialisation : p_i proportionnelle à exp(-D_i), c'est-à-dire la stratégie
    mixte d'un joueur qui ignorerait ses voisins. La segmentation finale est
    la stratégie la plus probable de chaque pixel.
    """
    if init_probs is None:
        logits = -game.unary
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
    else:
        p = init_probs.copy()

    history = {"potential": [], "max_change": [], "converged": False, "iterations": 0}
    for it in range(1, max_iter + 1):
        c = game.expected_costs(p)
        w = p * np.exp(-eta * (c - c.min(axis=-1, keepdims=True)))  # décalage pour la stabilité numérique
        p_new = w / w.sum(axis=-1, keepdims=True)
        delta = float(np.abs(p_new - p).max())
        p = p_new
        history["potential"].append(game.potential(p.argmax(axis=-1)))
        history["max_change"].append(delta)
        history["iterations"] = it
        if delta < tol:
            history["converged"] = True
            break
    return p.argmax(axis=-1), p, history
