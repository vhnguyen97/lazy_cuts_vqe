# Boucle de cutting-plane à lazy cuts avec échantillonneur variationnel (ATSP)

Code d'expérimentation pour le draft v2, « Quantum Integer Sampling with Lazy Constraint Generation ».
À chaque round, l'échantillonneur fournit des points entiers (des couvertures par cycles). Chaque point infaisable est séparé par ses SEC, et chaque tour échantillonné met à jour l'incumbent. Il n'y a ni branchement ni séparation fractionnaire.

## Fichiers

- `lazy_cut_vqe.py` est le module principal. Il contient l'espace des dérangements, l'ansatz de swaps partiels (simulation statevector exacte), l'analogue stochastique classique, le maître LP (HiGHS), la décomposition de Birkhoff–von Neumann et la boucle à lazy cuts avec les diagnostics du Théorème 1.
- `run_experiments.py` est le script d'expériences. Il gère la ligne de commande, l'exécution parallèle, les CSV et les tables de synthèse en Markdown et LaTeX.
- `test_lazy_cut_vqe.py` contient les tests unitaires : taille de l'espace, involutions, gradients adjoints contre différences finies, séparation, BvN, et l'oracle exact qui doit toujours trouver l'optimum.

Les dépendances sont `numpy` et `scipy` (`pytest` est optionnel). Le code a été testé avec Python 3.12, numpy 2.4 et scipy 1.17.

```bash
python test_lazy_cut_vqe.py
python run_experiments.py --ns 5 6 7 8 --seed 7 --trials 10 \
    --methods lp+vqe rand+vqe lp+stoch rand+stoch lp+bvn exact uniform \
    --layers 1 --shots 1000 --restarts 3 --maxiter 120 --ensemble-size 4 \
    --max-rounds 30 --stop theorem --R 5 --out results
```

## Méthodes (`--methods`)

Une méthode s'écrit `<init>+<échantillonneur>`, ou bien `exact` ou `uniform`.

| Méthode | Rôle dans le protocole (section 6 du draft) |
|---|---|
| `lp+vqe` | Le VQE, initialisé à partir de la décomposition BvN du LP courant (« LP warm start »). |
| `rand+vqe` | Le VQE seul, initialisé par des dérangements uniformes. C'est le test direct de l'hypothèse d'oracle entier. |
| `lp+stoch`, `rand+stoch` | Les mêmes portes, mais agissant sur des probabilités au lieu d'amplitudes (p → cos²θ p + sin²θ Sp). Elles isolent l'apport de l'interférence. |
| `lp+bvn` | Les mesures sont tirées directement des composantes BvN, sans circuit (baseline « LP seul »). |
| `exact` | Oracle exact : on renvoie l'argmin de H sur F_t. C'est la boucle de référence à maître entier exact (δ = 1). |
| `uniform` | Échantillonnage uniforme sur les dérangements. Il illustre que la convergence seule ne coûte rien (Remarque 1(iii)). |

## Options importantes

- `--stop theorem --R k` arrête après k rounds non productifs consécutifs (Théorème 1(b)).
- `--stop nonew` reproduit l'ancienne règle d'arrêt : on s'arrête quand aucune nouvelle SEC n'apparaît.
- Par défaut, on arrête aussi quand l'incumbent atteint la borne LP, ce qui donne un optimum certifié. `--no-certify` désactive ce critère ; c'est nécessaire pour mesurer le taux d'erreur de la règle du théorème, ou pour une boucle purement « lazy » sans LP.
- `--penalty` fixe M. La valeur par défaut est n(c_max − c_min) + 1, ce qui dépasse Δ et satisfait la Proposition 1.
- `--explore η` mélange une fraction η d'échantillonnage uniforme à chaque mesure. Cela garantit formellement l'Hypothèse 3 (δ > 0 dès qu'il existe un point améliorant), même si le VQE se bloque dans un minimum local.
- Le paramètre warm-start est activé par défaut : le premier restart repart des paramètres du round précédent. `--no-warm-params` le désactive.

## Sorties (`--out`)

- `runs.csv` contient une ligne par couple (instance, méthode) : incumbent, optimalité, gap, nombre de rounds, nombre de SEC, motif d'arrêt, δ minimal et médian sur les rounds non optimaux, nombre de rounds où le LP était fractionnaire, temps de calcul.
- `rounds.csv` contient une ligne par round : `delta_t` (probabilité exacte que le round soit productif, avec le nombre de mesures utilisé), `p_improve_shot` (même quantité pour une seule mesure), `p_ground` (masse sur les états fondamentaux de H), `p_F` (masse sur F_t), `productive`, la borne LP, l'indicateur de LP fractionnaire, le nombre de coupes et l'incumbent avant le round.
- `summary.md` et `summary.tex` donnent la table agrégée. La colonne « Err./R-stops » compte les arrêts par la règle du théorème qui renvoient un incumbent non optimal.
- `config.json` enregistre les arguments et les versions logicielles.

Avec un oracle et une optimisation du circuit déterministes, δ_t est calculé exactement à partir de la distribution de mesure. On peut donc tracer `min_t δ_t` en fonction de n, de la profondeur du circuit et du warm-start, et l'injecter dans les bornes du Théorème 1.

## Différences avec le prototype du draft v1

Les résultats ne reproduiront pas la table 1 du draft. Ce code suit les recommandations de la v2 :

1. **Domaine.** On travaille sur les dérangements, sans points fixes. Un swap qui créerait un point fixe laisse l'état inchangé, ce qui préserve l'involution S² = I et l'unitarité.
2. **Pénalité.** M dépasse Δ par défaut, au lieu de 10·max c.
3. **Règle d'arrêt.** Celle du Théorème 1 est utilisée par défaut.
4. **Ensemble.** On tire K états initiaux (K = `--ensemble-size`) selon les poids BvN, ou uniformément. L'objectif est la moyenne des énergies, comme dans le draft.

## Temps de calcul

Les mesures ont été prises sur un seul cœur. Un run `lp+vqe` à n = 8 prend environ 15 s s'il est certifié rapidement. Un run `rand+vqe` à n = 8 peut prendre environ 5 min sur 11 rounds. À n = 9, l'espace a 133 496 états et le temps est environ dix fois plus long. `--jobs` parallélise sur les instances et les méthodes.
