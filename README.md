# Segmentation d'images par équilibre de Nash

**Un jeu de potentiel entre pixels.** Projet de Théorie des jeux, USTHB, Faculté d'Informatique (2026–2027).

On segmente une image en niveaux de gris en la voyant comme un **jeu non coopératif** :

| Élément du jeu | Dans notre modèle |
|---|---|
| **Joueurs** | les pixels de l'image |
| **Stratégies** | les K étiquettes (classes) possibles |
| **Coût d'un pixel** | `C_i(k) = D_i(k) + β · (nombre de voisins qui ont une autre étiquette)` |
| **Solution** | un **équilibre de Nash** : aucun pixel n'a intérêt à changer seul d'étiquette |

- `D_i(k)` mesure à quel point l'intensité du pixel est compatible avec la classe k (attache aux données).
- Le second terme pousse le pixel à **se coordonner avec ses 4 voisins**.

Ce jeu est un **jeu de potentiel exact** (Monderer et Shapley, 1996). Son potentiel est l'énergie d'un champ de Markov de Potts. On en déduit, avec preuves dans le rapport :

1. un équilibre de Nash en stratégies pures **existe toujours** ;
2. les équilibres sont exactement les **minima locaux** du potentiel ;
3. la **meilleure réponse asynchrone converge** en un nombre fini d'étapes. La version synchrone, elle, peut osciller.

On calcule l'équilibre de deux façons :
- **Meilleure réponse en damier** (stratégies pures). Elle est vectorisée tout en gardant la garantie de convergence.
- **Dynamique du réplicateur** (stratégies mixtes, théorie des jeux évolutionnaire).

📄 **Rapport complet :** [`report/rapport.pdf`](report/rapport.pdf)

---

## Résultats principaux

Évaluation sur **300 images de test** avec vérité terrain : 200 scènes synthétiques à K = 2 ou 3 classes et 100 silhouettes de cheval bruitées. Il y a 20 images par condition, les comparaisons sont appariées et testées par un **test de Wilcoxon exact**. Le paramètre β est choisi sur des images de validation séparées.

| Comparaison (mIoU) | Résultat |
|---|---|
| Jeu (meilleure réponse) vs k-moyennes | jeu meilleur dans **10/10** conditions, 20 images sur 20 (p = 1,9·10⁻⁶) |
| Jeu (réplicateur) vs meilleure réponse | réplicateur meilleur sur les **200/200** images synthétiques |
| Jeu (réplicateur) vs filtre médian + k-moyennes | réplicateur meilleur dans **14/15** conditions, 20 images sur 20 à chaque fois |
| Vérification de la théorie (20 images) | damier : convergence et équilibre de Nash **100 %** ; synchrone : oscillation **100 %** |

Exemple : à K = 2 et σ = 0,4, le mIoU passe de **0,49** (k-moyennes) à **0,88** (filtre médian), puis **0,92** (jeu, réplicateur).

![Résultats qualitatifs](results/figures/exp2_qualitative.png)
![Robustesse au bruit](results/figures/exp2_noise_curves.png)

**Limite constatée.** Dans le cas le plus difficile (K = 3, σ = 0,3), le filtre médian fait mieux. L'estimation des paramètres des classes devient trop imprécise (voir la section 6 du rapport).

---

## Installation

```bash
git clone https://github.com/abderrahmanefrt/game-theory-segmentation.git
cd game-theory-segmentation
pip install -r requirements.txt
```

Il faut Python 3.9 ou plus récent. Toutes les données sont générées ou incluses dans scikit-image : **aucun téléchargement** n'est nécessaire.

## Utilisation

```python
from gtseg import segment, scores
from gtseg.data import synthetic_image

image, truth = synthetic_image(K=3, sigma=0.2, seed=0)
labels = segment(image, K=3, method="replicator", beta=3.0)
print(scores(truth, labels, K=3))   # {'accuracy': ..., 'miou': ..., 'dice': ...}
```

Méthodes disponibles : `"otsu"`, `"kmeans"`, `"median_kmeans"`, `"nash"` (meilleure réponse) et `"replicator"`.

Démonstration en ligne de commande, qui produit `demo_result.png` :

```bash
python demo.py --K 3 --sigma 0.2
python demo.py --image coins --K 2
```

## Reproduire toutes les expériences

```bash
python -m pytest -q              # tests des propriétés théoriques (potentiel exact, équilibre de Nash, ...)
python experiments/run_all.py    # 4 expériences + tableaux LaTeX du rapport (≈ 10 min)
cd report && pdflatex rapport.tex && pdflatex rapport.tex
```

| Script | Contenu |
|---|---|
| `experiments/exp1_beta_selection.py` | choix de β sur des images de validation, effet sur une structure fine |
| `experiments/exp2_noise.py` | robustesse au bruit, 5 méthodes, tests de Wilcoxon exacts |
| `experiments/exp3_convergence.py` | vérification de la théorie : potentiel, équilibre, oscillations |
| `experiments/exp4_natural_images.py` | silhouette naturelle (cheval) et images réelles |
| `experiments/make_tables.py` | génère les tableaux du rapport à partir des résultats |

Les résultats bruts (CSV, JSON) et les figures sont dans `results/`.

## Structure du dépôt

```
gtseg/                 bibliothèque
  game.py              le jeu : coûts, potentiel, test d'équilibre de Nash
  dynamics.py          meilleure réponse (damier / synchrone) et réplicateur
  baselines.py         Otsu, k-moyennes, médian + k-moyennes, statistiques des classes
  segment.py           interface commune segment(image, K, method, beta)
  metrics.py           exactitude, mIoU, Dice (avec alignement hongrois des étiquettes)
  data.py              scènes synthétiques, cheval, images réelles
experiments/           scripts des expériences
results/               résultats et figures
report/                rapport LaTeX et PDF
tests/                 tests unitaires
demo.py                démonstration rapide
```

## Équipe

SELLAMI Mohamed Amine, KEDJOUR Chakib Abderrahmane, FERHAT Abderrahmane. Encadrement : Dr. DAHMANI.

## Licence

MIT
