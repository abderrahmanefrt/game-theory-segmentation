"""Relance toutes les expériences dans l'ordre (≈ 10 à 15 minutes sur un portable).

    python experiments/run_all.py
"""

import time

import exp1_beta_selection
import exp2_noise
import exp3_convergence
import exp4_natural_images
import make_tables

if __name__ == "__main__":
    for name, module in [("Expérience 1 : choix de beta", exp1_beta_selection),
                         ("Expérience 2 : robustesse au bruit", exp2_noise),
                         ("Expérience 3 : convergence", exp3_convergence),
                         ("Expérience 4 : cheval et images réelles", exp4_natural_images)]:
        t0 = time.time()
        print(f"\n=== {name} ===")
        module.main()
        print(f"({time.time() - t0:.0f} s)")
    make_tables.noise_table()
    make_tables.horse_table()
    make_tables.convergence_table()
    print("Tableaux LaTeX du rapport régénérés (report/tables/).")
