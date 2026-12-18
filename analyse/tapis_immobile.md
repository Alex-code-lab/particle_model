# Étape 2 · Oscillations et propagation sur un tapis confluent

Dans le [simulateur 2D](../simuler_vagues_camp_2d.py), `--etape2` place 10 000 cellules immobiles sur 1 mm², à raison d’une cellule par carré de 10 µm de côté. Toutes ont les mêmes paramètres. Le modèle représente un tapis déjà compétent pour le relais avant agrégation. Le temps écoulé depuis le retrait de nourriture reste inconnu.

**Une cellule activée au repos suffit à déclencher une vague.** Elle disparaît après son passage. Les oscillations entretenues nécessitent de nouvelles tentatives aléatoires. Le modèle produit une réponse étendue environ toutes les 15 minutes sans utiliser cette valeur dans le calcul des trajectoires.

## Expériences reproductibles

```bash
python simuler_vagues_camp_2d.py --etape2 --video
python simuler_vagues_camp_2d.py --etape2 --depart 1 --duree 45
python simuler_vagues_camp_2d.py --etape2 --sans-relais --leger
python simuler_vagues_camp_2d.py --etape2 --taux 0 --leger
python calibrer.py --etape2
python -m unittest -v
```

Le réglage de l’étape 2 est regroupé dans `TAPIS`. La graine par défaut est 42. Chaque cellule démarre avec la même sensibilité $10/11$ et des concentrations nulles. Le domaine est périodique. Une onde qui sort à droite réapparaît à gauche. Cela peut donner l’impression d’un second foyer.

### Origine d’une vague

Les tentatives suivent un processus de Poisson homogène. Pour une surface de $A$ mm², le nombre moyen par minute est $A$ fois la valeur de `--taux`. À chaque tentative, on tire une cellule uniformément. Avec le réglage de départ, une tentative dure 0,5 min et il y a en moyenne une tentative par minute sur 1 mm². Cela donne en moyenne **0,5 cellule en tentative simultanément** sur les 10 000. Le nombre instantané fluctue.

Pendant la tentative, la composante d’activation de la synthèse utilise toute la fraction encore sensible $r$. La cellule conserve sa mémoire, son stock interne et sa loi d’export. Une tentative pendant l’adaptation peut échouer. La diffusion et la dégradation agissent pendant tout le calcul. La durée et la fréquence des tentatives sont des hypothèses exploratoires. Les observations de [Gregor et coll. (2010), figures 1 à 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3120019/) motivent l’étude d’une composante aléatoire. Elles ne fixent pas ces deux paramètres pour ce tapis.

Le fichier `initiations.csv` conserve le temps, l’identifiant et la position de chaque tentative, y compris les échecs. Avec `--depart N`, le bruit est remplacé par un seul groupe de N cellules voisines au centre, à partir de 1 min avec 9 s de décalage. Le témoin `--sans-relais` conserve les tentatives et la synthèse basale tout en supprimant l’activation de la synthèse par le cAMP extracellulaire.

### Changements biochimiques

Avec la [variante de l’étape 1](biochimie.md), même trois tentatives voisines ne déclenchent pas de réponse étendue sur le tapis. La diffusion dilue le signal près de la source. Pour tester une sensibilité accrue tout en gardant un tapis au repos en l’absence de tentative, trois paramètres ont été modifiés.

| Paramètre | Étape 1, variante | Étape 2 | Rôle |
| --- | ---: | ---: | --- |
| Échelle d’activation | 100 nM | 30 nM | Augmenter la réponse aux faibles signaux. Les deux classes d’affinité de cAR1, environ 30 et 300 nM, motivent l’ordre de grandeur testé [dans cette étude sur cAR1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6453136/). Une seule échelle effective est utilisée ici. |
| Terme basal de synthèse | 0,0001 | 0,00004 | Réduire l’activation uniforme du tapis au démarrage. Valeur exploratoire. |
| Dégradation extracellulaire $k_e$ | 3,6 min⁻¹ | 7,6 min⁻¹ | Ajustement numérique sur la cible de période. La demi-vie sans production est de 5,47 s. Il reste à la mesurer dans le milieu expérimental. |

La normalisation reste $K_R=100$ nM. Pour une concentration externe $C$ en nM et en dehors des tentatives, la fraction active est $Y=r C/(30+C)$. Le signal d’adaptation reste $a=C/10$. La loi de synthèse devient $3000\sigma (0{,}00004+Y^2)/(0{,}2575+Y^2)$. Le coefficient $\sigma=0{,}2365$ min⁻¹ et les autres constantes de l’étape 1 sont conservés. Le coefficient de diffusion est de 24 000 µm²/min.

Le contrôle par perfusion à 10 nM donne une demi-récupération en **3,29 min** et une sécrétion nette résiduelle de **11,0 % du pic** au bout de 5 min. Pour les quatre doses testées de 10 nM à 10 µM, les demi-récupérations vont de 3,03 à 3,29 min. Cet ordre de grandeur reste compatible avec [Dinauer et coll. (1980)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2111500/). En revanche, le pic interne simulé à 10 nM passe de 0,45 à 2,96 µM. L’amplitude est donc une vérification expérimentale importante.

## Mesurer un front qui change d’origine

[Le détecteur](propagation.py) suit sur chaque maille la première montée au-dessus de 20 nM, interpolée entre deux échantillons de 0,1 min. Ce seuil est réservé à l’analyse. Un épisode se termine lorsque tout le domaine est repassé sous le seuil. Le bilan signale un épisode encore en cours et l’exclut des calculs.

- Une **réponse étendue** atteint au moins 80 % des mailles. Son temps est la médiane des temps d’arrivée sur les mailles atteintes. À partir de quatre réponses, on rapporte la médiane des intervalles successifs, sans imposer de plage de périodes.
- Pour confirmer un **front radial**, le décalage entre les 10ᵉ et 90ᵉ percentiles des arrivées doit atteindre deux pas d’échantillonnage. On ajuste le temps d’arrivée à la distance périodique depuis le premier site activé entre deux mailles et 45 % du côté. La pente doit être positive et $R^2≥0{,}9$. La vitesse apparente est l’inverse de la pente.
- `episodes.csv` contient ces mesures. Le premier site franchissant 20 nM est une estimation de l’origine. Plusieurs foyers, des collisions ou des spirales peuvent échapper au critère radial. Deux vagues qui se chevauchent sans retour global sous le seuil peuvent être regroupées. Le détecteur ne permet pas de dénombrer les spirales.

## Résultats

Sur 120 min avec la graine 42, les **121 tentatives** concernent 118 cellules distinctes. Les huit épisodes atteignent tout le tapis, dont cinq satisfont au critère radial. L’intervalle médian vaut **15,32 min** et la vitesse apparente médiane **474 µm/min**. La première tentative survient à 2,40 min en (655, 455) µm. Le premier franchissement de 20 nM est détecté au même endroit à 3,54 min. Sur 600 min, le même tirage prolongé donne 40 réponses étendues, dont 24 radiales, et une médiane de 15,02 min.

| Témoin | Durée | Réponses étendues | Maximum de la moyenne spatiale |
| --- | ---: | ---: | ---: |
| Aucune tentative | 120 min | 0 | 0,146 nM |
| Tirage 42 sans relais | 120 min | 0 | 0,201 nM |
| Tirage 42 complet | 120 min | 8 | 264,2 nM |
| Cinétique de l’étape 1, trois cellules | 45 min | 0 | 0,902 nM |
| Étape 2, une cellule | 45 min | 1 | 267,8 nM |
| Étape 2, deux cellules | 45 min | 1 | 269,0 nM |
| Étape 2, trois cellules | 45 min | 1 | 269,8 nM |

### Réglage et robustesse

[Le calibrage](../calibrer.py) compare cinq valeurs de dégradation sur 150 min avec les graines 42, 3, 7 et 10. Pour être retenu, un réglage doit permettre de mesurer une période et au moins trois fronts radiaux sur chaque tirage. Le classement utilise l’erreur absolue moyenne à 15 min.

| $k_e$ (min⁻¹) | Moyenne des médianes (min) | Erreur absolue moyenne (min) |
| ---: | ---: | ---: |
| 7,0 | 14,12 | 0,88 |
| 7,3 | 14,54 | 0,46 |
| **7,6** | **15,03** | **0,29** |
| 7,9 | 15,40 | 0,40 |
| 8,2 | 15,77 | 0,77 |

Les graines de contrôle 100 à 107 donnent chacune dix réponses étendues sur 150 min, dont 4 à 10 fronts radiaux. Les médianes varient de **14,54 à 15,82 min**, avec une moyenne de **14,99 min** et une erreur absolue moyenne de 0,32 min. Ce contrôle évalue la variabilité des tirages avec les mêmes hypothèses. La cible de 15 min vient de la littérature et aucune série expérimentale du projet n’a servi à l’ajustement.

Le taux des tentatives compte également. Sur 150 min avec la graine 42, des taux de 0,25, 0,5, 1 et 2 tentatives/mm²/min donnent respectivement 15,86, 15,59, 15,32 et 13,87 min. À 0,25, un intervalle atteint près de 30 min. La période seule ne suffit donc pas à identifier le taux et $k_e$.

Sur 120 min, en passant de 10 à 5 µm par maille et de 0,05 à 0,025 min par pas, l’intervalle médian passe de 15,32 à 15,29 min et la vitesse médiane de 474 à 478 µm/min. Le nombre de fronts radiaux passe de cinq à quatre. Avec les grilles d’origine, les seuils de mesure de 10, 20, 50 et 100 nM donnent tous une médiane entre 15,30 et 15,33 min, mais respectivement 2, 5, 6 et 4 fronts radiaux. **La périodicité est mieux établie dans la simulation que la forme ou la vitesse de chaque front.**

Pour voir les anneaux sur 3 mm de côté, on peut utiliser `--taille 3000 --taux 0.12 --duree 45 --video --fps 8`. Ce réglage maintient environ une tentative par minute sur le domaine entier malgré sa surface neuf fois plus grande. Cette vue illustre la propagation. Les statistiques de période ci-dessus concernent uniquement le domaine de 1 mm de côté.
