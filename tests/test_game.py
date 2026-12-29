"""Tests unitaires : propriétés théoriques du jeu et des dynamiques.

Lancer avec :  python -m pytest -q
"""

import numpy as np

from gtseg import PixelLabelingGame, best_response_dynamics, replicator_dynamics, scores, segment
from gtseg.data import synthetic_image


def small_game(K=3, beta=1.5, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((12, 15))
    return PixelLabelingGame(img, np.linspace(0.2, 0.8, K), [0.2] * K, beta=beta)


def test_exact_potential_property():
    """Quand UN joueur change de stratégie, la variation de son coût est égale
    à la variation du potentiel : c'est la définition d'un jeu de potentiel exact."""
    game = small_game()
    rng = np.random.default_rng(1)
    labels = rng.integers(0, game.K, game.image.shape)
    for _ in range(200):
        i, j = rng.integers(0, labels.shape[0]), rng.integers(0, labels.shape[1])
        new = (labels[i, j] + rng.integers(1, game.K)) % game.K
        c = game.costs(labels)
        delta_cost = c[i, j, new] - c[i, j, labels[i, j]]
        moved = labels.copy()
        moved[i, j] = new
        delta_phi = game.potential(moved) - game.potential(labels)
        assert np.isclose(delta_cost, delta_phi)


def test_best_response_reaches_nash_and_decreases_potential():
    game = small_game()
    labels, hist = best_response_dynamics(game, schedule="checkerboard")
    assert hist["converged"]
    assert game.is_nash_equilibrium(labels)
    assert np.all(np.diff(hist["potential"]) <= 1e-9)  # le potentiel ne remonte jamais


def test_beta_zero_gives_independent_players():
    game = small_game(beta=0.0)
    labels, _ = best_response_dynamics(game)
    assert np.array_equal(labels, game.independent_best_response())


def test_replicator_returns_probability_distributions():
    game = small_game()
    labels, probs, _ = replicator_dynamics(game, max_iter=50)
    assert np.allclose(probs.sum(axis=-1), 1.0)
    assert np.all(probs >= 0)
    assert labels.shape == game.image.shape


def test_scores_are_invariant_to_label_permutation():
    truth = np.array([[0, 0, 1, 1], [2, 2, 1, 0]])
    perm = np.array([2, 0, 1])[truth]
    assert scores(truth, perm, 3)["miou"] == 1.0


def test_game_beats_pixelwise_kmeans_on_noisy_image():
    img, truth = synthetic_image(K=2, sigma=0.35, seed=123)
    s_kmeans = scores(truth, segment(img, 2, "kmeans"), 2)["miou"]
    s_game = scores(truth, segment(img, 2, "replicator", beta=2.0), 2)["miou"]
    assert s_game > s_kmeans + 0.2
