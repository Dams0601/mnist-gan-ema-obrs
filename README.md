# Améliorer un GAN MNIST sans toucher à son générateur : EMA des poids + rejet optimal (OBRS)

[![tests](https://github.com/Dams0601/mnist-gan-ema-obrs/actions/workflows/tests.yml/badge.svg)](https://github.com/Dams0601/mnist-gan-ema-obrs/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dams0601/mnist-gan-ema-obrs/blob/main/notebooks/demo.ipynb)

> **In English.** The generator architecture (an MLP) is fixed; only training and sample selection can change. Keeping an **exponential moving average of G's weights** (EMA) and **rejecting samples with the discriminator at a fixed budget** (Optimal Budgeted Rejection Sampling, Verine et al. 2024) divides the Inception FID by 3 (41.3 → 13.1, 5 paired seeds) and raises precision from 0.38 to 0.62 and recall from 0.41 to 0.52. Each method is isolated by ablation, 7 discarded methods are documented with their likely cause, and the evaluation uses two feature spaces, measured evaluation noise and paired seeds. Try it in one click with the Colab badge; the report exists in English ([report.pdf](report.pdf)).

Contrainte : l'architecture du générateur (un MLP) est imposée. Deux leviers seulement : **comment on
l'entraîne** et **quelles images on garde**. Le modèle final combine
- une **moyenne mobile des poids de G** (EMA, Yazıcı et al., 2019) à l'entraînement ;
- un **rejet optimal à budget fixé** (OBRS, Verine et al., 2024) à la génération : le discriminateur estime
  p/p̂ et décide quelles images garder, en tirant en moyenne K = 10 images par image gardée.

| 5 seeds appariées, epoch 100 | FID Inception ↓ | Précision ↑ | Rappel ↑ | KL classes ↓ |
|---|---|---|---|---|
| GAN fourni | 41,3 ± 2,3 | 0,377 | 0,406 | 0,084 |
| **EMA + OBRS K = 10** | **13,1 ± 1,3** | **0,624** | **0,524** | **0,050** |

**FID divisé par 3**, et 14,88 de FID sur la plateforme d'évaluation du cours (contre 39,1 pour le GAN fourni).

![Baseline, OBRS, EMA et EMA + OBRS](docs/images/comparaison.png)

| L'EMA : la moyenne des positions récentes de G se rapproche du centre | OBRS : D trie les sorties de G |
|---|---|
| ![EMA](docs/images/ema.gif) | ![OBRS](docs/images/obrs.gif) |

**Démo** : [notebooks/demo.ipynb](notebooks/demo.ipynb) (ou le badge Colab) génère des chiffres sur CPU, compare G seul et G + OBRS, fait varier le budget K et montre les images que D rejette.

**Ce que le projet montre**
- **Deux méthodes complémentaires, isolées par ablation** : l'EMA améliore la qualité et la couverture,
  OBRS corrige l'équilibre des classes ; on mesure chaque effet séparément, à seed égale.
- **Un protocole d'évaluation pensé pour ne pas se tromper soi-même** : deux espaces de features (un CNN
  MNIST qui voit les chiffres manquants, Inception qui voit le bruit), 5 seeds appariées, bruit
  d'évaluation mesuré, seed effondrée signalée et non cachée.
- **Des diagnostics de cause** : moyenner 3 checkpoints sans réentraîner reproduit ~85 % du gain de l'EMA.
- **7 méthodes testées et écartées** (normalisation spectrale, TTUR, R1, feature matching…), documentées
  avec leur cause probable (Annexe A).
- **Une analyse franche des limites** (seed rendue favorable, sélection sur le test, etc.).

**Rapport** : [report.pdf](report.pdf) (EN) · [report_fr.pdf](report_fr.pdf) (FR) · **Slides** : [slides.pdf](slides.pdf) ·
**Explications détaillées** : [docs/explications.md](docs/explications.md)

## Contexte et auteurs
Projet du cours *DataLab* du M2 IASD (Université Paris Dauphine-PSL), groupe 20, avec Antoine Delacour et
Firas Ferchichi. **Damien Roy** : contributeur principal (méthodes, code, expériences, rapport).

## Démarrage rapide

```bash
pip install -r requirements.txt
python generate.py --batch_size 256    # 10 000 PNG 28 x 28 dans samples/, à partir de checkpoints/, sur CPU (~10 s)
python -m pytest tests                # 23 tests, ~15 s sur CPU
```

`checkpoints/` contient `G.pth` (G EMA de `runs/ema9999_seed1`, epoch 100), `D.pth` et `obrs.json` (K = 10, constante c).

## Résultats détaillés

Moyenne ± écart-type sur 5 seeds appariées, epoch 100, 10 000 images contre MNIST test, k = 3. La seed 5 s'effondre avant
l'epoch 10, avec ou sans EMA : elle est retirée des moyennes, décision prise après avoir vu l'effondrement. Tableau complet : [results/summary.md](results/summary.md).

| | FID CNN ↓ | KL classes ↓ | FID Inception ↓ | Précision Inception ↑ | Rappel Inception ↑ | Rappel CNN ↑ |
|---|---|---|---|---|---|---|
| Baseline (100 epochs) | 74,4 ± 4,7 | 0,084 ± 0,008 | 41,3 ± 2,3 | 0,377 ± 0,014 | 0,406 ± 0,033 | 0,668 ± 0,008 |
| OBRS K = 10 | 50,8 ± 14,2 | 0,055 ± 0,023 | 39,7 ± 3,7 | 0,370 ± 0,012 | 0,406 ± 0,025 | 0,663 ± 0,015 |
| EMA | 64,2 ± 8,6 | 0,084 ± 0,011 | 15,1 ± 0,5 | 0,586 ± 0,007 | 0,541 ± 0,007 | 0,729 ± 0,011 |
| **EMA + OBRS K = 10** | **44,3 ± 17,6** | **0,050 ± 0,019** | **13,1 ± 1,3** | **0,624 ± 0,019** | 0,524 ± 0,021 | 0,719 ± 0,016 |

- **Comparaison appariée** : à seed égale, les fichiers `D_epoch100.pth` des runs EMA et `baseline` sont identiques.
  L'entraînement est le même, seul le G sauvegardé change.
- **Les deux méthodes corrigent des défauts différents.** L'EMA améliore surtout la qualité et la couverture : sur chacune des
  5 seeds, le FID Inception baisse de 23 à 29 points et le rappel Inception monte de 0,09 à 0,16. En CNN, son gain est plus modeste et
  plus variable, et elle ne change presque pas le KL.
- **OBRS corrige les classes** : dans l'espace qui voit les chiffres manquants, OBRS seul fait plus que l'EMA seule (FID CNN
  74,4 → 50,8 contre 64,2). Contre l'EMA seule, le KL baisse sur les 5 seeds, et le FID Inception baisse et la précision monte partout. Le FID CNN dépend de la seed : il baisse de 2 à 39 points sur 4 seeds et monte de 5 sur la seed 3. OBRS perd
  aussi un peu de rappel (Inception 0,541 → 0,524). Une partie pourrait venir de l'estimateur k-NN : avec les rayons d'avant le rejet,
  le rappel CNN remonte sur 4 seeds sur 5, mais baisse sur la seed 3 ([results/estimator.md](results/estimator.md)). Test fait en CNN seulement.
- **OBRS ne bat pas DRS** : à K = 10, l'écart apparié moyen est de −0,5 en FID CNN, de l'ordre du bruit d'évaluation
  (écart-type de 0,46 sur 3 tirages du modèle rendu, [results/eval_noise.md](results/eval_noise.md)), et de −0,05 en FID Inception, sur 5 seeds.
  Sur les seeds 0 à 2, OBRS gagnait partout : la seed 3 (+13,7) annule cet avantage.

**Tendance en décroissance de l'EMA** (avec OBRS K = 10, seeds 0 à 2, communes à tous les réglages,
[figures/ema_decay.pdf](figures/ema_decay.pdf)) :

| décroissance | FID Inception ↓ | Précision Inception ↑ | Rappel Inception ↑ | Rappel CNN ↑ | FID CNN ↓ |
|---|---|---|---|---|---|
| 0 (sans EMA) | 40,0 | 0,370 | 0,401 | 0,666 | 41,8 |
| 0,99 | 28,1 | 0,427 | 0,467 | 0,729 | 35,7 |
| 0,999 | 19,1 | 0,505 | 0,524 | 0,747 | 30,8 |
| **0,9999** (rendu) | **12,7** | **0,624** | 0,526 | 0,720 | 32,1 |

Plus la moyenne est longue, plus le FID Inception et la précision s'améliorent ; le rappel Inception plafonne et le rappel
CNN recule un peu à 0,9999. Le FID Inception n'a pas encore plafonné.

**Tendance en budget K** (EMA 0,9999, 5 seeds, [figures/budget.pdf](figures/budget.pdf)) : le FID Inception se stabilise à
partir de K = 5 (13,2, puis 13,1 à K = 10), et le FID CNN et le KL baissent jusqu'à K = 10 (49,9 → 44,3 et 0,061 → 0,050). Le
rappel ne bouge plus entre K = 5 et K = 10 (0,527 et 0,524 en Inception, 0,719 en CNN). Avec r exact, augmenter K ne peut pas
nuire au sens de la f-divergence : une règle de budget 5, divisée par 2, donne la même loi au budget 10. Avec r̂, ce n'est plus garanti :
K = 5 et K = 10 sont équivalents en Inception, et K = 10 gagne en KL et en FID CNN sur 4 seeds sur 5, mais perd sur la seed 3. Nous rendons K = 10 ; K = 5 était notre soumission précédente.

**D'où vient le gain de l'EMA ?** (Seeds 0 à 2, [results/cause.md](results/cause.md), [results/diagnostics_ema9999.md](results/diagnostics_ema9999.md).)
Moyenner les poids de trois checkpoints de la baseline (epochs 80, 90, 100), sans réentraîner, fait tomber le FID Inception de
42,4 à 19,3 et monter le rappel de 0,396 à 0,510 : environ 85 % du gain de l'EMA. Un filtre médian sur les images de la
baseline, lui, ne reproduit pas le gain (FID 42,4 → 45,5), mais ce test est grossier : il abîme aussi de vraies images
(FID Inception 1,8 → 23,7). Le bruit de pixels de l'EMA (0,0105) est inférieur à celui de MNIST (0,0137) : les images sont peut-être
trop lissées, ce qui pourrait flatter l'espace Inception.

**Images générées** (seed 1, epoch 100, 64 premières images, sans tri) :

![Baseline, OBRS, EMA et EMA + OBRS](docs/images/comparaison.png)

Baseline et EMA partagent les mêmes z : le plus souvent, on retrouve le même chiffre à la même place, avec des traits plus
propres pour l'EMA. OBRS garde d'autres images, donc ses grilles ne se comparent pas case par case.

**Score plateforme** (FID / précision / rappel) : G seul 39,1 / 0,715 / 0,514 ; OBRS K = 5 sans EMA 36,50 / 0,712 / 0,502 ;
**EMA + OBRS K = 10 (décroissance 0,9999) : 14,88 / 0,885 / 0,579.** La seed 1 étant favorable, ce score est optimiste par rapport aux moyennes ci-dessus.

**Coût** ([results/timing.md](results/timing.md), un seul nœud, seed 0) : 4,2 s par epoch sans EMA, 5,0 s avec, sur une seule
mesure. 10 000 images sur CPU en 23,7 s avec l'EMA seule et 20,9 s à K = 10, malgré environ 100 000 tirages de G au lieu de 10 000.
Selon la configuration, la génération varie de 18 à 33 s, sans lien net avec K : le coût d'OBRS reste sous le bruit de mesure.
Calibration de c : 7,5 s, une seule fois.

## Les deux méthodes

**EMA : moyenne mobile des poids de G** (Yazıcı et al., 2019). Notre hypothèse : G oscille parce qu'il poursuit un D qui bouge. On garde
une copie dont les poids suivent `G_ema = 0,9999 · G_ema + 0,0001 · G` après chaque pas de G, et c'est elle qu'on
sauvegarde (`train.py --ema 0.9999`, `ema_update` dans `utils.py`). Avec 938 pas par epoch, 0,9999 moyenne environ 10 epochs. D, les pertes et l'architecture ne changent pas.

**OBRS : rejet optimal à budget fixé** (Verine et al., 2024). G propose des images et D décide : une image est gardée
avec la probabilité `a(x) = min(1, c · exp(logit D(x)))`, où `exp(logit D)` estime `p / p̂`. `c` est réglé une fois, par
dichotomie sur 50 000 images d'une autre seed, pour garder 1 image sur K (`obrs.py`, rangé dans `checkpoints/obrs.json`).
`generate.py` l'applique dès que ce fichier existe (`--no_rejection` pour l'ignorer).

OBRS retire des images, il ne peut pas en créer : il ne fait pas monter le rappel. Il fallait donc une méthode à
l'entraînement, et l'EMA laisse D intact, ce qui garde OBRS valable.

## Reproduire

Sur Juliet, depuis le dossier du projet (`runs/` n'existe que là-bas, il n'est pas versionné) :

```bash
python -c "import evaluate; evaluate.load_inception()"   # une fois : les nœuds de calcul n'ont pas internet
bash scripts/run.sh baseline "0 1 2 3 4 5"   # 1 job par seed : entraînement si besoin, courbe, grille OBRS / DRS
bash scripts/run.sh ema9999 "0 1 2 3 4 5"    # mêmes seeds, avec --ema 0.9999 (ema99 et ema : 0,99 et 0,999, seeds 0, 1, 2)
bash scripts/timing.sh          # 1 job : coûts sur un seul nœud -> results/timing.md
bash scripts/diagnostics.sh     # 1 job : bruit, filtre médian, r̂, moyenne de checkpoints, sélection sur une moitié du test
python make_figures.py          # results/summary.md, figures/*.pdf, depuis results/results.csv
python report_figures.py        # figures du rapport
python obrs.py --run_dir runs/ema9999_seed1 --epoch 100 --seed 1 --K 10 --export checkpoints
```

Attention : la dernière commande remplace les fichiers de `checkpoints/`.

## Évaluation

`evaluate.py` compare 10 000 images générées aux 10 000 images de MNIST test, dans deux espaces :
- `cnn` : un petit CNN entraîné une fois sur MNIST (`eval/mnist_cnn.pth`). Il sert seulement à juger, jamais dans le GAN ;
- `inception` : Inception-v3 de torchvision. Ces FID ne se comparent pas à ceux de la littérature.

Mesures : FID, précision et rappel k-NN (k = 3), KL de la part de chaque chiffre contre l'uniforme. Les deux espaces
se complètent ([results/sanity_checks_cnn.md](results/sanity_checks_cnn.md)) : le CNN voit les chiffres manquants mais
pas le bruit, Inception voit le bruit mais à peine les chiffres manquants.

```bash
python evaluate.py samples --name essai --space cnn   # ajoute une ligne à results/results.csv
python evaluate.py --sanity --space cnn               # vérifie le juge sur de vraies images
```

## Fichiers du projet

| fichier | rôle |
|---|---|
| `model.py` | G (inchangé) et D |
| `train.py`, `utils.py` | entraînement, options des méthodes, sauvegarde toutes les 10 epochs dans `runs/` |
| `obrs.py` | OBRS, DRS, calibration de c, export vers `checkpoints/` |
| `generate.py` | les 10 000 PNG de la soumission |
| `evaluate.py` | le juge |
| `experiments.py` | courbe d'entraînement et grille de rejet d'un run |
| `make_figures.py` | tableaux et figures depuis `results/results.csv` |
| `timing.py` | coûts d'entraînement et de génération |
| `diagnostics.py` | tests ciblés : bruit de pixels, filtre médian, qualité de r̂, moyenne de checkpoints, sélection sur une moitié du test, biais k-NN, bruit d'évaluation |
| `report_figures.py`, `report/` | figures et source LaTeX du rapport |
| `notebooks/demo.ipynb` | démo exécutable sur Colab ou sur CPU |
| `tests/` | tests pytest (CPU, sans MNIST) : rejet, calibration, EMA, chargement, métriques, `generate.py` |
| `scripts/` | lanceurs Slurm |
| `results/`, `figures/` | résultats (`results/results.csv` : une ligne par évaluation) et figures |
| [docs/explications.md](docs/explications.md) | explications détaillées et questions probables du jury |

L'ancienne version du projet (branche `version-complete`) n'existe que dans le dépôt du cours, pas dans cette copie.

## Limites

- **Sélection sur le test.** En choisissant la décroissance et K sur une moitié de MNIST test, on retient 0,9999 et K = 10
  (seeds 0 à 2, [results/split.md](results/split.md)). Le FID Inception varie de moins de 0,5 entre les moitiés : le biais est faible.
- **La seed rendue est favorable.** La seed 1 est celle de la soumission précédente, elle n'a pas été choisie sur ces résultats, mais
  elle est la meilleure des 5 avec EMA + OBRS en FID Inception (11,9), FID CNN (22,9) et KL (0,025) : son score est optimiste
  par rapport aux moyennes.
- **Robustesse.** Si G s'effondre, sa moyenne aussi (1 seed sur 6). OBRS peut dégrader une seed, et trois seeds nous
  avaient fait surestimer son avantage sur DRS.
- **Mécanisme.** La moyenne des poids suffit presque. De l'epoch 50 à 100, le FID Inception de G remonte sur 4 pas sur 25, celui de
  l'EMA jamais, mais l'EMA lisse par construction : l'oscillation de G reste une hypothèse, nous n'avons pas suivi les poids.
- **Le rappel CNN recule un peu entre 0,999 et 0,9999** (0,747 → 0,720 avec OBRS K = 10), et 0,9999 est le plus grand réglage testé.
- **Les classes dérivent en fin d'entraînement** : avec l'EMA aussi, le FID CNN et le KL remontent après l'epoch 80 en moyenne.
  Nous n'avons pas choisi l'epoch sur ces mesures : tout est comparé à l'epoch 100.
- **D a été entraîné contre le G courant, pas contre sa moyenne.** Nous ne détectons pas d'interaction entre OBRS K = 10 et l'EMA
  (seeds 0 à 4), mais 5 seeds ne verraient qu'une forte interaction. Le seul D réentraîné essayé, contre G et non G EMA, était pire.

## Annexe A : méthodes testées et écartées

Chaque méthode a été testée avec un seul réglage : ces résultats valent pour notre cas, pas pour la méthode en général.
Les causes indiquées sont des explications probables, sauf mention contraire.

| méthode | option | seeds | résultat | cause probable |
|---|---|---|---|---|
| Normalisation spectrale de D | `--spectral_norm` | 3 | FID CNN 517,6, rappel CNN 0,003 ; OBRS sans effet | D très plat : écart de logits de 0,14 à 0,40 contre 1,66 ; cause exacte non prouvée |
| TTUR (D à 4e-4) | `--lr_d 0.0004` | 3 | 1 effondrement sur 3 ; pas de gain fiable sur les 2 autres | D et G se déséquilibrent dès le début (avant l'epoch 10) |
| TTUR + perte sur le logit | `--lr_d 0.0004 --logit_loss` | 3 | 2 effondrements sur 3 | la saturation à logit 17 (mesurée) n'est pas la cause principale |
| Pénalité R1 (γ = 10) | `--r1 10` | 1 | FID Inception 67,6, OBRS sans gain ; KL très bon (0,010) | D trop aplati, γ non réglé |
| Feature matching | `--feature_matching` | 1 | précision Inception 0,245 ; FID Inception 50,4 | diversité gagnée au prix de la qualité |
| 200 epochs | `--epochs 200` | 1 | KL 0,461, FID CNN 244,8 ; OBRS ne corrige pas | les classes dérivent ; coût d'entraînement doublé |
| D réentraîné contre G figé | (ancienne version) | 3 | FID CNN 88,3 contre 48,2 à K = 5 | classifieur très sûr de lui : poids concentrés sur quelques images (ESS 0,02 %) |

![Normalisation spectrale, TTUR effondré et 200 epochs](docs/images/echecs.png)

Bilan sur 15 entraînements distincts : 3 effondrements sur 6 avec D à 4e-4, 1 sur 9 à 2e-4 (la seed 5). L'effondrement n'est
donc pas propre à TTUR, et cet écart n'est pas statistiquement concluant.

## Annexe B : pistes non testées

- **KL directe (f-GAN)** : changer la perte de G pour viser le rappel, en gardant D en BCE, donc compatible avec OBRS.
- **PR-divergence** (Verine et al., 2023) : viser explicitement un compromis précision-rappel.
- **OBRS de bout en bout** (Verine et al., 2024) : intégrer le rejet à l'entraînement.

## Licence
MIT, voir [LICENSE](LICENSE).
