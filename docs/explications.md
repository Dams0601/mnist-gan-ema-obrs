# Explications du projet, étape par étape

Ce document explique chaque changement apporté au code de départ : le problème, ce qu'on a fait, et comment
le présenter. Il suit l'ordre chronologique du projet. Le modèle rendu est **EMA 0,9999 + OBRS K = 10** : les résultats sont
dans le README et en 4.8 à 4.10, les sections 4.2 à 4.7 racontent les essais qui ont précédé. Les sections 4.8 et 4.9 donnent
les chiffres de l'époque (3 seeds, K = 5) ; la section 4.10 les remplace.

## Avant de commencer : les branches Git

- **`main`** : la version rendue, celle que lit la plateforme d'évaluation.
- **`clean`** : la branche de travail. Elle repart du dossier de l'enseignant et ajoute une étape à la fois.
- **`version-complete`** : une étiquette (tag) sur l'ancienne version du projet, avec l'ancien rapport. On peut
  toujours y revenir avec `git checkout version-complete`.

---

## Étape 1 : la baseline

### 1.1 Le bug de `generate.py`

**Problème.** La dernière couche de G est un `tanh` : chaque pixel généré est entre **-1 (noir) et 1
(blanc)**. Or `save_image` attend des pixels entre **0 et 1** et met à 0 tout ce qui est négatif. Toutes les
nuances entre le noir et le gris moyen devenaient noires (un pixel gris moyen, 0 en sortie de `tanh`,
devenait noir) : le bord gris des traits disparaissait.

**Correction.** On enregistre `(x + 1) / 2` : -1 devient 0, 0 devient 0,5, 1 reste 1.

**Preuve que c'était important.** De vraies images MNIST passées par l'ancien chemin obtiennent une FID CNN de
**10,5**, contre **2,5** par le nouveau. Même des images parfaites étaient mal notées.

> **À dire** : « Le générateur sort des pixels dans [-1, 1] à cause du tanh, mais l'enregistrement attendait
> [0, 1] et tronquait les négatifs. On a remis à l'échelle. Sur de vraies images, ce bug seul faisait passer
> la FID de 2,5 à 10,5. »

### 1.2 Entraîner 100 epochs au lieu de 10

**Problème.** Le G fourni (10 epochs) ne produit presque que des 8 (99,5 %). Sa précision est excellente
(0,98) mais son rappel est nul : il ne dessine qu'un chiffre. C'est un **effondrement de modes**
(*mode collapse*).

**Ce qu'on a fait.** Mêmes réglages (architecture, perte, Adam lr 2·10⁻⁴, batch 64), seulement 100 epochs.
À l'epoch 100 : rappel ≈ 0,67, tous les chiffres apparaissent, mais en proportions inégales (≈ 17 % de 1,
3 % de 2).

> **À dire** : « La configuration fournie n'avait pas convergé. Ce n'est pas une amélioration du modèle, c'est
> une baseline correcte. On n'a changé que le nombre d'epochs. »

### 1.3 La seed

Une seed est le point de départ du générateur de nombres aléatoires : même seed, mêmes tirages, même
résultat. Dans un GAN, trois sources de hasard, toutes fixées :
1. les poids initiaux de G et D (`set_seed` dans `utils.py`) ;
2. les vecteurs de bruit `z` tirés à chaque batch (`set_seed`) ;
3. l'ordre de présentation des images MNIST (`generator=torch.Generator().manual_seed(seed)` du `DataLoader`).

**Pourquoi 3 seeds (0, 1, 2).** Deux entraînements avec des seeds différentes ne donnent pas le même modèle :
la FID CNN varie d'environ ±5 d'une seed à l'autre. Un gain de 2 points sur une seule seed peut être du
hasard ; avec 3 seeds, on voit s'il dépasse ce bruit.

### 1.4 Un checkpoint toutes les 10 epochs

Avant, `train.py` écrasait `checkpoints/G.pth`. Maintenant chaque run écrit
`runs/baseline_seed<seed>/G_epoch010.pth` ... `G_epoch100.pth` : on peut tracer les métriques en fonction de
l'epoch et voir pourquoi 10 epochs ne suffisaient pas.

### 1.5 Petits changements techniques

- Le chargeur des données de test (créé mais jamais utilisé) est supprimé.
- `pin_memory` n'est activé que sur GPU (optimisation de transfert vers la carte graphique).
- `trange` affiche une barre de progression.
- `save_models` « déballe » `DataParallel` (l'emballage de PyTorch pour plusieurs GPU), pour que le fichier se
  recharge sur une seule machine.
- `load_model` accepte un nom de fichier (`G_epoch100.pth` et pas seulement `G.pth`).
- `generate.py` reçoit `--seed`, `--checkpoint_dir`, `--checkpoint`, `--out_dir`. Sans option, il fait
  exactement ce qu'attend la plateforme : 10 000 PNG dans `samples/` à partir de `checkpoints/G.pth`.
- `scripts/train.sh` lance 3 jobs (une seed chacun) avec 8 cœurs et 32 Go : avec 28 cœurs et 256 Go, les
  jobs restaient bloqués dans la file d'attente.

### 1.6 Vérification

Une epoch avec l'ancien et le nouveau code, même seed : G et D sont **identiques octet pour octet**. Les
modèles déjà entraînés sur Juliet correspondent donc au code rendu ; rien à réentraîner.

---

## Étape 2 : le juge (`evaluate.py`)

### 2.1 Pourquoi un juge

Pour dire qu'une méthode « améliore » G, il faut une mesure fixe, la même pour toutes les expériences. Le juge
compare **10 000 images générées** aux **10 000 images de MNIST test**.

### 2.2 Pourquoi des features et pas des pixels

Deux images du même chiffre peuvent avoir des pixels très différents (un trait décalé d'un pixel). On passe
donc chaque image dans un réseau déjà entraîné, qui la résume en un vecteur (les « features ») : deux images
qui se ressemblent pour ce réseau ont des features proches.

### 2.3 Deux espaces de features

- **`cnn`** : un petit réseau entraîné une fois à reconnaître les chiffres (99,2 % de réussite), 128 nombres
  par image. **Il ne sert qu'à juger**, jamais dans le GAN ni dans la méthode : la consigne de ne pas mettre
  de CNN dans le GAN est respectée.
- **`inception`** : un grand réseau entraîné sur ImageNet, la référence habituelle de la FID, 2 048 nombres
  par image.

Les sanity checks (2.7) montrent qu'ils ne voient pas les mêmes défauts.

### 2.4 La FID

On résume le nuage des features réelles et celui des features générées chacun par une gaussienne (un centre,
une forme d'étalement). La FID est la distance entre ces deux gaussiennes : ‖μ_r − μ_f‖² compare les centres,
le terme de trace compare les étalements. **Plus bas = mieux** ; 0 si les deux nuages ont même centre et
même étalement.

Limite : un seul nombre qui mélange qualité et diversité. Quand elle baisse, on ne sait pas si les images sont
plus belles ou si les chiffres sont mieux répartis. D'où les deux mesures suivantes.

### 2.5 Précision et rappel (k-NN)

Autour de chaque vraie image, on dessine une boule de rayon = distance à sa 3ᵉ plus proche voisine (k = 3).
L'union des boules représente « la zone des vraies images ».
- **Précision** : part des images générées qui tombent dans cette zone. *Les images sont-elles réalistes ?*
- **Rappel** : l'inverse, part des vraies images qui tombent dans les boules des images générées.
  *G couvre-t-il toute la variété de MNIST ?*

Exemple : le G fourni (que des 8) a une précision de 0,98 mais un rappel de 0.

**À bien comprendre** : vraies images contre vraies images ne donne **pas 1**, mais 0,85 / 0,88 avec k = 3
(0,98 avec k = 10). L'estimateur dépend de k et du nombre d'images. On compare toujours à k fixé, et la valeur
sur de vraies images sert de plafond.

> **À dire** : « La précision et le rappel théoriques sont une propriété des distributions. Nous n'en avons
> qu'une estimation, sur des échantillons finis, qui donne un seul point et dépend de k. »

### 2.6 L'équilibre des classes

Le CNN prédit le chiffre de chaque image générée ; on calcule la part de chaque chiffre, puis le KL par
rapport à 10 % partout :
- tous à 10 % : **KL = 0** ;
- seulement 0 à 4 (20 % chacun) : KL = log 2 ≈ **0,69** ;
- seulement des 8 : KL = log 10 ≈ **2,30** ;
- notre G à l'epoch 100 : KL ≈ **0,084** (17 % de 1, 3 % de 2).

### 2.7 Les sanity checks : vérifier le juge avant de lui faire confiance

On applique le juge à de vraies images modifiées de façon contrôlée, dont on connaît la bonne réponse
(`python evaluate.py --sanity --space cnn`) :

| test | attendu | CNN | Inception |
|---|---|---|---|
| MNIST train contre test | FID basse, P et R élevés | FID 2,6, P 0,85, R 0,88 | correct |
| chiffres 0 à 4 seulement | rappel divisé par deux | **R 0,48**, FID 264 | le voit à peine (FID 9) |
| bruit léger (σ = 0,1) | qualité en baisse | **P 0,90** : ne le voit pas | **P 0, R 0** |
| bruit fort (σ = 0,5) | qualité effondrée | **P 0,84** : toujours pas | P 0, R 0 |

**Conclusion.** Le CNN voit les **chiffres manquants** mais pas le **bruit** (il reconnaît encore un 3 bruité
comme un 3). Inception voit le bruit mais à peine les chiffres manquants. Les deux se complètent.

### 2.8 Détails techniques

- **`as_png`** arrondit les vraies images à 256 niveaux de gris, comme un fichier PNG : vraies et fausses
  images subissent le même traitement.
- **Cache `eval/ref_test_<espace>.npy`** : les features de MNIST test sont calculées une seule fois
  (Inception est lent).
- **Verrou dans `save_row`** : les 3 jobs Slurm écrivent dans le même `results/results.csv` sans se marcher dessus.

### 2.9 Ce qui a été retiré

La densité et la couverture (variantes de précision / rappel qui ne changeaient aucune conclusion), les
graphiques des sanity checks (le tableau suffit), un correctif de la FID pour un cas numérique jamais
rencontré.

**Vérification** : sur les mêmes 10 000 images, l'ancien et le nouveau juge donnent exactement les mêmes
chiffres (FID 74,82, P 0,8195, R 0,6415), et le tableau des sanity checks est identique.

---

## Étape 3 : la méthode (`obrs.py`)

### 3.1 L'idée : trier les images de G au lieu de modifier G

À l'epoch 100, G produit trop de 1, pas assez de 2, et quelques images ratées. Au lieu de réentraîner G, on
lui fait produire **plus d'images que nécessaire** et on en **jette une partie**. G n'est pas modifié ; c'est
D, le discriminateur déjà entraîné avec G, qui décide quoi garder. C'est de l'**échantillonnage par rejet**.

### 3.2 Pourquoi D sait quoi garder

On note `p` la densité des vraies images et `p̂` celle des images de G. Le rapport `r(x) = p(x) / p̂(x)` dit
si une image `x` est **sous-produite** par G (`r > 1` : on en voudrait plus) ou **sur-produite** (`r < 1` :
trop de 1, ou une image ratée que les vraies données ne contiennent presque jamais).

On ne connaît pas `r`, mais D l'estime. Le D optimal d'un GAN vaut `D = p / (p + p̂)`, donc
`D / (1 − D) = p / p̂ = r`, et `log r = logit D` (la sortie de D avant la sigmoïde). C'est ce que calcule
`d_logit`. **Attention** : ce n'est exact que si D est optimal ; notre D en est une approximation.

### 3.3 Le rejet exact et son coût

Avec le vrai `r`, garder `x` avec probabilité `r(x) / M` (où `M` = la plus grande valeur de `r`) donne
exactement les vraies données. Mais en moyenne on ne garde qu'une image sur `M` ; chez nous `M ≥ 670`. Il
faudrait des centaines de tirages par image.

### 3.4 Le budget K et la règle OBRS

On fixe un **budget K** : en moyenne K tirages de G par image gardée (K = 5 : on garde 1 image sur 5). Verine
et al. (le papier de l'enseignant) montrent que la meilleure règle à budget fixé est

    a(x) = min(1, c · r(x))     avec c choisi pour que la moyenne de a vaille 1/K.

Elle est optimale pour toutes les f-divergences (théorème 3.1, démontré avec le vrai `r`). Intuition :
- les images avec `c · r ≥ 1` (bien réalistes, ou de classes rares) sont **toujours gardées** ;
- les autres sont gardées avec une probabilité proportionnelle à `r` : plus une image est sur-produite ou
  ratée, plus elle est jetée.

**Deux régimes** : à petit K, `c` est grand, presque tout est gardé et seules les images de `r` très faible
(ratées) partent : la qualité monte. À grand K, `c` est petit, `a = c · r` presque partout : on repondère
vers les vraies proportions, les classes se rééquilibrent.

Dans le code, `accept_prob` calcule `min(1, c · r) = exp(min(0, logit + log c))` (calcul en logarithmes pour
éviter les débordements numériques).

### 3.5 Trouver c : la dichotomie (`calibrate`)

Plus `c` est grand, plus on garde d'images. On cherche donc `c` comme on cherche un mot dans un dictionnaire :
on coupe l'intervalle en deux, on regarde si le taux d'acceptation est trop haut ou trop bas, on garde la bonne
moitié, 100 fois. Ce taux est mesuré sur un **pool** de 50 000 images de G (`pool_logits`), tirées avec une
autre seed (`seed + 10000`) que les images évaluées : on ne règle pas `c` sur les images qu'on note ensuite.
`c` est calculé **une seule fois**, à l'export, et rangé dans `checkpoints/obrs.json`.

### 3.6 DRS, la méthode de comparaison

DRS (Azadi et al., 2019) est une autre règle de rejet fondée sur D. On la règle sur le **même budget K**
(même taux d'acceptation 1/K) pour une comparaison équitable : même G, même D, mêmes `z`, seule la règle change.

### 3.7 Échantillonner (`sample`) et `generate.py`

`sample` tire des `z` par lots, fait passer les images dans D, tire un nombre uniforme par image et garde
l'image si ce nombre est sous `a(x)`, jusqu'à 10 000 images gardées. Les tirages se font sur CPU : la même
seed donne les mêmes images sur CPU et sur GPU.

`generate.py` regarde si `checkpoints/obrs.json` existe : si oui, il charge D et applique OBRS ; sinon (ou avec
`--no_rejection`), il génère comme avant. Dans les deux cas : exactement 10 000 PNG dans `samples/`.

`python obrs.py --run_dir runs/baseline_seed1 --seed 1 --K 5` calcule `c` et copie G, D et `obrs.json` dans
`checkpoints/`.

### 3.8 Coût

Avec K = 5, il faut environ 50 000 tirages de G au lieu de 10 000. Une première mesure donnait environ 1 s
de plus sur CPU (8,8 s au total contre 7,8 s), le reste étant le démarrage et l'écriture des PNG. Sur Juliet, les mesures varient de 18 à 33 s sans lien net avec K : le coût d'OBRS reste sous le bruit de mesure ([results/timing.md](../results/timing.md)). L'entraînement,
lui, n'est pas refait.

### 3.9 Vérification

- `c` recalculé avec le nouveau code : log c = −1,15576017, contre −1,15576016 dans la soumission (écart
  d'arrondi CPU / GPU à la 8ᵉ décimale).
- Les 10 000 images OBRS sont identiques à celles de l'ancien code ; FID CNN 48,5 (74,8 sans OBRS).
- Sans `obrs.json`, les images sont identiques à celles de l'étape 1.

---

## Étape 4 : une 2ᵉ méthode à l'entraînement, et les expériences

Cette étape suit l'ordre des essais. La normalisation spectrale (4.2 à 4.5) a échoué, TTUR, R1, le feature matching et
200 epochs aussi (4.6, 4.7). La méthode retenue est l'EMA (4.8, 4.9).

### 4.1 Pourquoi une 2ᵉ méthode

Score de la plateforme : G seul FID 39,1 / précision 0,715 / rappel 0,514 ; G + OBRS (K = 5)
36,5 / 0,712 / 0,502. OBRS améliore la FID mais **ne peut pas améliorer le rappel** : il ne fait que retirer
des images de G, il ne crée jamais un chiffre ou un style que G ne produit pas. Le rappel est notre point
faible ; il faut donc agir **pendant l'entraînement**, pour que G soit plus divers.

### 4.2 La normalisation spectrale de D (Miyato et al., 2018)

**L'idée.** Chaque couche linéaire de D multiplie son entrée par une matrice W. La « pente » maximale de la
couche (de combien une petite variation de l'entrée peut être amplifiée) est la plus grande valeur singulière
de W, notée σ(W). La normalisation spectrale remplace W par W / σ(W) : chaque couche a une pente au plus 1,
donc D tout entier ne peut pas changer d'avis brutalement entre deux images proches.

**Pourquoi ça aide G.** Un D trop « tranchant » donne à G des gradients instables : G saute d'un mode à
l'autre ou s'effondre sur quelques chiffres. Un D plus lisse donne un signal plus régulier, ce qui stabilise
l'entraînement et, en général, améliore la diversité (le rappel).

**Pourquoi ça peut aider OBRS.** OBRS utilise `exp(logit D)` comme estimation de `r = p / p̂`. Un D plus lisse
a des logits moins extrêmes. Or l'échec du D réentraîné venait justement de logits trop étalés. C'est une
**hypothèse** que l'expérience testera.

**En pratique.** Une option `spectral_norm` dans `Discriminator` (`model.py`) entoure chaque couche de
`nn.utils.spectral_norm`, qui estime σ(W) par itération de puissance à chaque pas d'entraînement. Le générateur
ne change pas ; le reste de l'entraînement non plus (perte, Adam lr 2·10⁻⁴, batch 64, 100 epochs : même
budget de calcul). `python train.py --seed 0 --spectral_norm` écrit dans `runs/sn_seed0/`. Sans l'option,
D est exactement celui de l'enseignant.

`obrs.load_D` reconnaît un D normalisé à son fichier (clés `weight_orig`) et le reconstruit correctement ;
`generate.py` l'utilise, donc la soumission peut contenir l'un ou l'autre D.

### 4.3 Le plan d'expérience : une seule chose change à la fois

| | sans OBRS | avec OBRS (K = 1,5 ... 10) |
|---|---|---|
| D de l'enseignant (`baseline`) | effet de rien | effet d'OBRS seul |
| D normalisé (`sn`) | effet de la normalisation seule | effet des deux |

Chaque case : 3 seeds, 10 000 images, les deux espaces. DRS est évalué aux mêmes budgets que OBRS, pour la
comparaison à budget égal. On compare aussi K = 2 et K = 5 pour la soumission : nos mesures Inception
montraient une meilleure précision à petit budget.

### 4.4 Les fichiers

- `experiments.py curve` : G seul évalué aux epochs 10, 20, ..., 100 (la courbe d'entraînement).
- `experiments.py rejection` : à l'epoch 100, G seul puis OBRS et DRS pour K = 1,5, 2, 3, 5, 10. Le `z` est
  le même pour toutes les configurations (comparaison appariée), le pool de calibration utilise une autre
  seed. Le taux d'acceptation réellement mesuré est enregistré (colonne `acceptance` de `results/results.csv`).
- `scripts/run.sh <variante> [seeds]` (`baseline`, `ema`, `sn`, `ttur`...) : un job Slurm par seed ; entraîne si besoin, puis lance les deux expériences.
  Les images ne sont pas écrites sur disque : elles sont arrondies comme des PNG (`evaluate.as_png`) et
  notées directement, plus une grille des 64 premières dans `runs/<variante>_seed<seed>/grids/`.

---

### 4.5 Résultat de la normalisation spectrale : un échec

Sur 3 seeds, à l'epoch 100 : FID CNN 517,6 contre 77,1 pour le D fourni, rappel 0,003 contre 0,666. OBRS ne
rattrape rien (510,3 à K = 5). Le code est correct : les couches ont bien une norme de 1 et les gradients circulent.

Sur la seed 0, les logits de D sont écrasés : l'écart moyen entre vraies et fausses images vaut 0,37 contre 1,65
pour le D fourni, alors que ses fausses images sont bien plus mauvaises. L'explication la plus cohérente : D ne
donne plus assez de signal à G, et comme r̂ = exp(logit) varie à peine, OBRS rejette presque au hasard. C'est une
déduction, pas une preuve. Le réglage diffère aussi de Miyato et al. (MLP, Adam par défaut, un pas de D par pas
de G) : on conclut donc à un échec dans ce réglage, pas à un échec de la méthode en général.

### 4.6 Le tri de quatre candidats (seed 0)

Comme OBRS lit exp(logit D), on ne garde que des méthodes qui laissent D entraîné avec la BCE. Chaque run ne change
qu'une chose par rapport à la référence (`baseline_seed0`, 100 epochs, déjà évaluée) :

| run | ce qui change | où | idée |
|---|---|---|---|
| `ttur` | `--lr_d 0.0004` : D apprend deux fois plus vite que G | `train.py` | un D plus à jour donne un meilleur signal à G |
| `r1` | `--r1 10` : pénalité (γ/2) · E[‖∇ₓ logit D(x)‖²] sur les vraies images | `r1_penalty` dans `utils.py` | D reste plat autour des données, sans être bridé partout |
| `fm` | `--feature_matching` : G rapproche la moyenne des 256 valeurs de `D.features` sur ses images et sur les vraies | `G_train` dans `utils.py` | G cherche à couvrir les données plutôt qu'à tromper D |
| `long` | `--epochs 200` | `scripts/run.sh` | G progressait encore à l'epoch 100 ; coût d'entraînement doublé, donc pas comparable à budget égal |

Les valeurs 0,0004 et γ = 10 sont des choix de départ classiques, non réglés. Une seule seed ne sert qu'à éliminer
(le bruit entre seeds est d'environ ±5 en FID CNN) : la méthode retenue sera relancée sur 3 seeds.

Sans ces options, l'entraînement reste identique bit à bit à l'ancien code (vérifié sur 20 pas, poids et pertes).

### 4.7 L'effondrement de TTUR à la seed 1, et le test `--logit_loss`

Sur 3 seeds, TTUR n'est pas fiable : la seed 0 est très bonne, la seed 2 n'améliore pas le FID Inception (48,5 contre
42,4), et la seed 1 s'effondre. Sur cette dernière, les 64 images de la grille sont le même motif de points : l'écart
entre images vaut 0,008 (0,351 pour la seed 0) et le FID est identique au chiffre près de l'epoch 50 à 100.

Le logit de D sur ces images vaut +153,8 : c'est G qui trompe D, et non D qui écrase G. Or D finit par une sigmoïde
suivie de `nn.BCELoss` : en float32, à partir d'un logit d'environ 17, la sigmoïde arrondit à 1 et le gradient vaut
exactement 0, pour D comme pour G. Ce blocage est mesuré. La raison pour laquelle G atteint ce seuil reste une hypothèse.

`--logit_loss` calcule la même perte sur le logit (`BCEWithLogitsLoss`) : le gradient de D sur ces images reste 1.
Le test a échoué : avec cette perte, TTUR s'effondre sur 2 seeds sur 3 (0 et 1). Le FID n'est plus figé, il change
par paliers, mais G reste sur une seule image. Le blocage à 17 n'est donc pas la cause principale.

Bilan à ce stade, sur 12 runs : 3 effondrements sur 6 avec D à 4e-4, aucun sur 6 avec D à 2e-4 (la section 4.10 corrige ce
bilan : la seed 5 s'effondre aussi à 2e-4). Les runs sains de TTUR n'apportent pas de gain : FID Inception moyen d'environ
42, contre environ 41,6 à 2e-4. Les deux pertes étant équivalentes, `baseline_logit` ne montre pas une amélioration :
ces runs servent de répétitions et mesurent le bruit (FID Inception de 38 à 44 selon le run).

### 4.8 Dernier essai : moyenne mobile des poids de G (EMA)

`--ema 0.999` garde une copie de G dont les poids suivent une moyenne glissante, mise à jour après chaque pas de G
(`ema_update` dans `utils.py`), et c'est cette copie qui est sauvegardée. G oscille parce qu'il poursuit D : la
moyenne lisse ces oscillations. Avec 938 pas par epoch, 0,999 moyenne environ la dernière epoch.

D et les pertes ne changent pas, et la moyenne ne tire aucun nombre aléatoire : à seed égale, l'entraînement suit
celui de `baseline_seed*`, et seul le G sauvegardé diffère. La comparaison est donc appariée seed par seed. On le
vérifie en comparant les fichiers `D_epoch100.pth` des deux runs. Limite : D a été entraîné contre le G courant,
pas contre sa moyenne.

Critère fixé avant de voir les résultats : EMA + OBRS K = 5 doit battre OBRS K = 5 sur les 3 seeds, en FID Inception
et sans baisse du rappel. Sinon, on arrête les expériences.

**Résultat : le critère est rempli sur les 3 seeds.** Avec OBRS K = 5, le FID Inception passe de 39,5 à 19,0, le rappel
Inception de 0,390 à 0,525 et le FID CNN de 48,2 à 38,1. Les fichiers `D_epoch100.pth` sont bien identiques à ceux de
la baseline : la comparaison est parfaitement appariée. Les deux méthodes se complètent : l'EMA apporte le rappel et le
FID Inception (22,3 sans OBRS), OBRS le FID CNN (67,9 → 38,1) et les classes (KL 0,088 → 0,051).

### 4.9 La tendance en décroissance, et d'où vient le gain

**Balayage de la décroissance** (3 seeds, avec OBRS K = 5) : le FID Inception passe de 39,5 sans EMA à 27,7 (0,99), 19,0 (0,999)
et 13,0 (0,9999), la précision Inception de 0,386 à 0,628. Le rappel Inception plafonne (0,525 puis 0,530) et le rappel CNN recule
un peu (0,749 puis 0,719). Le FID Inception n'a pas plafonné, mais nous n'allons pas plus loin : à 0,99999, environ 39 % du poids
de la moyenne irait encore aux poids initiaux après 100 epochs. **La soumission est alors `runs/ema9999_seed1` avec K = 5.**

**Test ciblé** (`diagnostics.py`, EMA 0,999). Notre première idée était que l'EMA retire du bruit de pixels. Si c'était tout,
un filtre médian sur les images de la baseline devrait reproduire le gain. Ce n'est pas le cas : la précision Inception monte
(0,371 → 0,476), mais le rappel baisse (0,396 → 0,349) et le FID empire (42,4 → 45,5). Le bruit joue donc sur la précision,
mais l'EMA apporte autre chose. Le filtre abîme aussi de vraies images (FID Inception 1,8 → 23,7) : ce test ne chiffre pas la part
exacte du bruit.

**D contre le G moyenné.** Avec le même D, E[r̂] passe de 1,24 à 1,40 et l'ESS de 2,9 % à 3,9 % : ces écarts sont du même ordre que
le bruit entre seeds. Un D réentraîné n'est donc pas nécessaire ici.

### 4.10 Les 6 seeds, K = 10 et les derniers tests

**La seed 5 s'effondre.** Avec les seeds 3, 4 et 5, baseline et EMA, un entraînement échoue avant l'epoch 10 (un seul motif,
KL = ln 10, rappel 0). L'EMA n'y change rien : c'est le même entraînement, et la moyenne d'un G effondré reste effondrée. Nous la
comptons à part : les moyennes portent sur 5 seeds. Bilan : 3 effondrements sur 6 avec D à 4e-4, 1 sur 9 à 2e-4. L'effondrement
n'est donc pas propre à TTUR.

**Ce qui tient.** Sur les 5 seeds, l'EMA baisse le FID Inception de 41,3 à 15,1 et monte le rappel Inception de 0,406 à 0,541,
sur chaque seed. En CNN, le gain est plus modeste et plus variable (FID 74,4 → 64,2) : OBRS seul y fait plus (50,8). Les deux méthodes
corrigent donc des défauts différents : l'EMA la qualité et la couverture, OBRS l'équilibre des classes.

**Pourquoi OBRS perd du rappel** (`diagnostics.py --estimator`, seeds 0 à 4, en CNN). Le théorème conserve le rappel avec r exact. Mais le
rappel k-NN dépend des rayons : OBRS concentre l'échantillon, et le rayon médian baisse sur 4 seeds sur 5. Avec les rayons d'avant
le rejet, le rappel remonte sur 4 seeds sur 5 (0,719 → 0,724 en moyenne), mais baisse sur la seed 3, où OBRS concentre les 6. Ce biais
pourrait donc expliquer une partie de la perte, pas toute. Test non fait en Inception : il était trop lent sur CPU.

**Ce qui tombe.** OBRS ne bat plus DRS : l'avantage vu sur les seeds 0 à 2 disparaît avec la seed 3 (écart moyen de −0,5 en FID CNN
à K = 10). OBRS n'améliore pas non plus le FID CNN de chaque seed : il monte de 5 sur la seed 3, où les 6 passent de 9 à 19 %.

**Pourquoi K = 10.** Avec r exact, augmenter K ne peut pas nuire. Prenons une règle a de budget 5 : la règle a / 2 accepte deux fois
moins, donc son budget est 10, mais elle donne exactement la même loi, puisque la loi obtenue est proportionnelle à p̂ · a. Tout ce qui
est possible à K = 5 l'est donc à K = 10, et l'optimum à K = 10 est au moins aussi bon. Avec r̂, ce n'est plus garanti : plus K monte,
plus la sélection repose sur r̂. Les mesures disent : K = 10 gagne en FID et en KL sur 4 seeds sur 5, perd sur la seed 3, et le rappel
ne bouge pas entre K = 5 et K = 10. Sur la seed 1 rendue, FID CNN 30,6 → 22,9 et KL 0,041 → 0,025.

**D'où vient le gain, deuxième test** (`diagnostics.py --cause`, seeds 0 à 2). Moyenner les poids de trois checkpoints de la baseline
(epochs 80, 90, 100), sans réentraîner, fait tomber le FID Inception de 42,4 à 19,3 et monter le rappel de 0,396 à 0,510 : environ 85 % du
gain de l'EMA. C'est cohérent avec un G qui oscille autour d'une meilleure solution. De l'epoch 50 à 100, le FID Inception de G remonte sur
4 pas sur 25, celui de l'EMA jamais, mais l'EMA lisse par construction, et nous n'avons pas suivi les poids. À 0,9999, le filtre médian ne reproduit toujours pas le gain, et le bruit de l'EMA (0,0105) passe sous celui de MNIST
(0,0137) : les images sont peut-être trop lissées, ce qui pourrait flatter Inception.

**Sélection sur le test** (`diagnostics.py --split`, seeds 0 à 2). En choisissant la décroissance et K sur une moitié de MNIST test, on
retient 0,9999 et K = 10, et l'autre moitié donne un FID Inception de 13,4 (13,7 à K = 5). Le biais de sélection est faible.

**Score plateforme.** EMA + OBRS K = 10 obtient FID 14,88, précision 0,885, rappel 0,579, contre 39,1, 0,715 et 0,514 pour G seul : le gain se confirme sur un évaluateur externe, y compris en rappel. Nous n'avons pas de score pour l'EMA seule : ce chiffre ne sépare pas les deux méthodes.

**Compatibilité.** L'effet moyen d'OBRS K = 10, sans EMA puis avec, vaut −1,6 et −2,0 en FID Inception, −23,6 et −19,9 en FID CNN,
−0,029 et −0,034 en KL (seeds 0 à 4). Chaque écart apparié est inférieur à son écart-type entre seeds : nous ne détectons pas d'interaction, mais 5 seeds ne verraient qu'une forte interaction. Cela ne prouve pas qu'un D adapté à G EMA n'aiderait pas : nous gardons le D d'origine parce que le seul D réentraîné essayé, contre G, était pire. E[r̂] ne dit rien de l'utilité de D pour OBRS : c absorbe tout biais d'échelle.

## Questions probables du jury

| question | réponse courte |
|---|---|
| Vous avez utilisé un CNN alors que c'était interdit ? | La consigne porte sur le GAN. Notre CNN ne sert qu'à évaluer, comme Inception pour la FID ; il n'influence jamais la génération. |
| Pourquoi vos FID ne sont pas comparables aux papiers ? | Poids d'Inception de torchvision, pas ceux de TensorFlow de la littérature. Nos valeurs se comparent entre elles. |
| Pourquoi la précision n'est pas 1 sur de vraies images ? | Estimation avec k voisins sur 10 000 images ; elle dépend de k (0,85 à k = 3, 0,98 à k = 10). |
| Pourquoi plusieurs seeds ? | Mesurer la variabilité entre entraînements pour ne pas prendre du bruit pour un gain. 3 seeds nous avaient trompés sur OBRS contre DRS, d'où les 6 seeds de la baseline et de l'EMA retenue. |
| Pourquoi exclure la seed 5 ? | Son entraînement s'effondre avant l'epoch 10, avec ou sans nos méthodes : critère objectif, indépendant de la méthode, mais décidé après avoir vu l'effondrement. Le rapport le dit et donne les valeurs sur 6 seeds. La seed 4 ou la seed 3, elles, restent : leur entraînement est normal. |
| Pourquoi K = 10 et pas K = 5 ? | Avec r exact, augmenter K ne peut pas nuire. C'est vrai au sens de la f-divergence, pas forcément pour le FID. Mesuré : équivalents en Inception, mieux en KL et FID CNN sur 4 seeds sur 5, rappel inchangé. Pas de garantie avec r̂ : la seed 3 recule. |
| L'EMA fait-elle tout ? | Non : en FID CNN, OBRS seul fait plus que l'EMA seule (50,8 contre 64,2). L'EMA domine en Inception et en rappel, OBRS sur les classes. Le score plateforme ne sépare pas les deux. |
| Pourquoi 100 epochs ? | À 10 epochs, G n'a pas convergé : presque que des 8, rappel nul. |
| OBRS modifie-t-il le générateur ? | Non. G et D sont figés ; OBRS choisit seulement quelles images de G garder. |
| Pourquoi logit D estime log r ? | Le D optimal vaut p / (p + p̂), donc D / (1 − D) = p / p̂. Notre D n'est qu'approché. |
| OBRS peut-il créer des chiffres que G ne produit pas ? | Non, le rejet ne fait que retirer des images : il améliore la précision, pas le rappel. |
| Comment est choisi c ? | Par dichotomie, pour garder en moyenne 1 image sur K, sur 50 000 images d'une autre seed. |
| Pourquoi avoir essayé la normalisation spectrale ? | OBRS ne peut pas augmenter le rappel, il fallait agir à l'entraînement. Dans notre réglage, elle a échoué : FID CNN de 517,6, D très plat. |
| Pourquoi l'EMA améliore-t-elle G ? | Moyenner trois checkpoints de la baseline donne déjà environ 85 % du gain en FID Inception : c'est bien la moyenne des poids. Notre hypothèse est que G oscille parce qu'il poursuit D : les courbes de FID vont dans ce sens, mais nous n'avons pas suivi les poids. |
| Pourquoi 0,9999 ? | Tendance mesurée sur les seeds 0 à 2 : le FID Inception et la précision s'améliorent quand la moyenne s'allonge. Choix fait parmi 3 réglages, confirmé sur une moitié de test séparée. |
| L'EMA est-elle compatible avec OBRS ? | D et les pertes ne changent pas, donc oui. Limite : D a été entraîné contre le G courant, pas sa moyenne, mais nous ne détectons pas d'interaction entre l'EMA et OBRS, à la précision de 5 seeds. |
| Est-ce une comparaison équitable ? | À seed égale, les fichiers `D_epoch100.pth` des runs EMA et `baseline` sont identiques : même entraînement, seul le G sauvegardé change. |
| Pourquoi cette seed ? | La seed 1 était déjà celle de la soumission précédente : on ne l'a pas choisie sur les résultats EMA. Elle se trouve être la meilleure des 5 avec EMA + OBRS : son score est donc optimiste, et le rapport le dit. |
