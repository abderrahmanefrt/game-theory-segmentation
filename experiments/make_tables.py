"""
Génère les tableaux LaTeX du rapport à partir des résultats (results/*.json).

    python experiments/make_tables.py

Les fichiers sont écrits dans report/tables/ : les chiffres du rapport
viennent donc directement des expériences, sans recopie à la main.
"""

import os

from common import ROOT, load_json

OUT = os.path.join(ROOT, "report", "tables")
os.makedirs(OUT, exist_ok=True)
METHODS = ("otsu", "kmeans", "median_kmeans", "nash", "replicator")


def fr(x, d=3):
    return f"{x:.{d}f}".replace(".", "{,}")


def cell(text, best):
    mean, std = text.split(" ± ")
    s = f"{fr(float(mean))} $\\pm$ {fr(float(std))}"
    return f"\\textbf{{{s}}}" if best else s


def pval(p):
    if p < 1e-4:
        mant, exp = f"{p:.1e}".split("e")
        return f"${mant.replace('.', '{,}')}\\cdot 10^{{{int(exp)}}}$"
    return fr(p, 4)


def noise_table():
    data = load_json("exp2_summary.json")
    lines = []
    for K in (2, 3):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{Scène à $K = {K}$ classes}}}} \\\\")
        for row in [r for r in data["summary"] if r["K"] == K]:
            best = max(METHODS, key=lambda m: row[m + "_mean"])
            cells = " & ".join(cell(row[m], m == best) for m in METHODS)
            lines.append(f"{fr(row['sigma'], 2)} & {cells} \\\\")
        lines.append("\\midrule" if K == 2 else "")
    with open(os.path.join(OUT, "noise.tex"), "w") as f:
        f.write("\n".join(lines))

    tl = []
    names = {"replicator": "Réplicateur", "median_kmeans": "Médian+KM", "nash": "Meill. réponse", "kmeans": "K-moyennes"}
    for t in data["tests"]:
        tl.append(f"{t['K']} & {fr(t['sigma'], 2)} & {names[t['A']]} vs {names[t['B']]} & "
                  f"{t['A_wins']}/{t['n_nonzero']} & {pval(t['p_exact'])} \\\\")
    with open(os.path.join(OUT, "tests.tex"), "w") as f:
        f.write("\n".join(tl))


def horse_table():
    data = load_json("exp4_horse_summary.json")
    lines = []
    for row, t in zip(data["summary"], data["tests"]):
        best = max(METHODS, key=lambda m: row[m + "_mean"])
        cells = " & ".join(cell(row[m], m == best) for m in METHODS)
        lines.append(f"{fr(row['sigma'], 2)} & {cells} & {t['A_wins']}/{t['n_nonzero']} & {pval(t['p_exact'])} \\\\")
    with open(os.path.join(OUT, "horse.tex"), "w") as f:
        f.write("\n".join(lines))


def convergence_table():
    c = load_json("exp3_convergence.json")
    r = load_json("exp2_convergence_runtime.json")
    pct = lambda x: f"{100 * x:.0f}~\\%"  # noqa: E731
    lines = [
        f"Meilleure réponse en damier & {pct(c['checkerboard']['converged_rate'])} & "
        f"{pct(c['checkerboard']['nash_rate'])} & {pct(c['checkerboard']['monotone_rate'])} & "
        f"{pct(c['checkerboard']['oscillation_rate'])} & {fr(c['checkerboard']['sweeps_mean'], 1)} \\\\",
        f"Meilleure réponse synchrone & {pct(c['synchronous']['converged_rate'])} & "
        f"{pct(c['synchronous']['nash_rate'])} & {pct(c['synchronous']['monotone_rate'])} & "
        f"{pct(c['synchronous']['oscillation_rate'])} & {fr(c['synchronous']['sweeps_mean'], 1)} \\\\",
    ]
    with open(os.path.join(OUT, "convergence.tex"), "w") as f:
        f.write("\n".join(lines))

    names = {"otsu": "Otsu", "kmeans": "K-moyennes", "median_kmeans": "Médian + K-moyennes",
             "nash": "Jeu : meilleure réponse", "replicator": "Jeu : réplicateur"}
    tl = []
    for m in METHODS:
        it = f"{fr(r[m]['iterations_mean'], 1)}" if "iterations_mean" in r[m] else "--"
        cv = f"{100 * r[m]['converged_rate']:.0f}~\\%" if "converged_rate" in r[m] else "--"
        tl.append(f"{names[m]} & {fr(1000 * r[m]['time_mean_s'], 1)} & {it} & {cv} \\\\")
    with open(os.path.join(OUT, "runtime.tex"), "w") as f:
        f.write("\n".join(tl))


if __name__ == "__main__":
    noise_table()
    horse_table()
    convergence_table()
    print("Tableaux écrits dans", OUT)
