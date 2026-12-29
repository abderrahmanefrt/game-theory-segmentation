"""
Expérience 3 — Convergence vers l'équilibre (vérification de la théorie).

* Meilleure réponse en damier (asynchrone) : le potentiel doit décroître à
  chaque balayage et la dynamique doit s'arrêter sur un équilibre de Nash.
* Meilleure réponse synchrone (tous les pixels en même temps) : aucune
  garantie, on s'attend à des oscillations.
* Réplicateur : évolution de la variation maximale des stratégies mixtes.
"""

import numpy as np

from common import COLORS, TEST_SEEDS, load_json, plt, save_json, savefig
from gtseg import best_response_dynamics, replicator_dynamics
from gtseg.data import synthetic_image
from gtseg.segment import build_game

K, SIGMA = 3, 0.25


def main():
    beta = load_json("beta_selected.json")

    # ---- statistiques sur les 20 images de test
    stats = {"checkerboard": [], "synchronous": [], "replicator": []}
    for seed in TEST_SEEDS:
        img, _ = synthetic_image(K, SIGMA, seed)
        game = build_game(img, K, beta["nash"])
        for schedule in ("checkerboard", "synchronous"):
            labels, h = best_response_dynamics(game, schedule=schedule, max_sweeps=100)
            stats[schedule].append({
                "sweeps": h["sweeps"], "converged": h["converged"], "oscillating": h["oscillating"],
                "is_nash": game.is_nash_equilibrium(labels),
                "monotone": bool(np.all(np.diff(h["potential"]) <= 1e-9)),
                "final_potential": h["potential"][-1]})
        game_r = build_game(img, K, beta["replicator"])
        _, _, hr = replicator_dynamics(game_r)
        stats["replicator"].append({"iterations": hr["iterations"], "converged": hr["converged"]})

    out = {}
    for sched in ("checkerboard", "synchronous"):
        s = stats[sched]
        out[sched] = {"converged_rate": float(np.mean([x["converged"] for x in s])),
                      "oscillation_rate": float(np.mean([x["oscillating"] for x in s])),
                      "nash_rate": float(np.mean([x["is_nash"] for x in s])),
                      "monotone_rate": float(np.mean([x["monotone"] for x in s])),
                      "sweeps_mean": float(np.mean([x["sweeps"] for x in s])),
                      "sweeps_max": int(np.max([x["sweeps"] for x in s]))}
    out["replicator"] = {"converged_rate": float(np.mean([x["converged"] for x in stats["replicator"]])),
                         "iterations_mean": float(np.mean([x["iterations"] for x in stats["replicator"]]))}
    out["setting"] = {"K": K, "sigma": SIGMA, "n_images": len(TEST_SEEDS)}
    save_json(out, "exp3_convergence.json")
    print(out)

    # ---- courbes sur une image (graine 0)
    img, _ = synthetic_image(K, SIGMA, 0)
    game = build_game(img, K, beta["nash"])
    _, h_async = best_response_dynamics(game, schedule="checkerboard")
    _, h_sync = best_response_dynamics(game, schedule="synchronous", max_sweeps=30)
    _, _, h_rep = replicator_dynamics(build_game(img, K, beta["replicator"]))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    ax = axes[0]
    ax.plot(h_async["potential"], "o-", color=COLORS["nash"], label="damier (asynchrone)")
    ax.plot(h_sync["potential"], "s--", color="#A33A2C", label="synchrone")
    ax.set_title(r"Potentiel $\Phi$ par balayage")
    ax.set_xlabel("balayage")
    ax.set_ylabel(r"$\Phi(x)$")
    ax.legend()
    ax = axes[1]
    ax.semilogy(np.arange(1, len(h_async["changes"]) + 1), np.maximum(h_async["changes"], 0.8), "o-",
                color=COLORS["nash"], label="damier (asynchrone)")
    ax.semilogy(np.arange(1, len(h_sync["changes"]) + 1), np.maximum(h_sync["changes"], 0.8), "s--",
                color="#A33A2C", label="synchrone")
    ax.set_title("Pixels qui changent de stratégie")
    ax.set_xlabel("balayage")
    ax.set_ylabel("nombre de pixels (échelle log)")
    ax.legend()
    ax = axes[2]
    ax.semilogy(h_rep["max_change"], color=COLORS["replicator"])
    ax.axhline(1e-3, color="gray", ls=":", label="seuil d'arrêt 10⁻³")
    ax.set_title("Réplicateur : variation maximale de $p_i$")
    ax.set_xlabel("itération")
    ax.set_ylabel(r"$\max_i \|p_i^{t+1} - p_i^t\|_\infty$")
    ax.legend()
    savefig(fig, "exp3_convergence.png")


if __name__ == "__main__":
    main()
