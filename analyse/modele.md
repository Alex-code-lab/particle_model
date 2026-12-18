# Analyse du modèle de cAMP avant agrégation

## Ce que le réglage permet de reproduire

La cible fournie est une période d’environ 15 minutes tirée de la littérature. Sur huit placements indépendants du réglage, les périodes médianes au centre vont de 14,70 à 15,47 min, avec une moyenne de 15,01 min. Le modèle produit des fronts sortants sans horloge imposée. L’emplacement du foyer est favorisé par une densité initiale plus élevée au centre.

Cette simulation représente une fenêtre de développement à paramètres fixes. [Gregor et coll. (2010), figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3120019/) rapportent des événements d’abord sporadiques espacés de 15 à 30 min, puis un raccourcissement vers 8 et 6 min dans leurs conditions. Leur capteur mesure le cAMP **cytosolique**. Ici, la période est mesurée sur le cAMP **extracellulaire**. Le modèle reproduit une périodicité choisie, sans reproduire l’attente après privation, la variabilité initiale ni l’accélération de la fréquence au cours du développement. Aucune courbe expérimentale propre au projet n’a servi à l’ajustement.

## Diagnostic de la version précédente

L’audit porte sur `simuler_vagues_camp_2d.py` au commit `bd3a34d`. Les données du 7 juin correspondent à une version encore antérieure, avec notamment une diffusion de 400 au lieu de 5 000 µm²/min et une autre loi de sécrétion.

| Point contrôlé | Conséquence pour les oscillations ou les performances |
| --- | --- |
| Recharge des pionnières | Après une impulsion, la recharge idéale demandait au moins ln(0,96/0,25)/0,05 ≈ 26,91 min. Avec les 2,8 min du pulse, deux départs autonomes d’une même pionnière étaient séparés d’au moins 29,71 min. Un signal ou une PDE élevés allongeaient ce délai. Plusieurs sources pouvaient néanmoins donner une période collective différente. |
| Mémoire des relais | Une seule exposition au-dessus de 30 nM suffisait à armer durablement une cellule. Une fois récupérée, elle pouvait réémettre **à bas signal** sans sollicitation du front suivant. Le minimum théorique pour ce cycle était d’environ 9,26 min. Dans les sorties du 7 juin, les 4 605 relais avaient déjà été activés au moins une fois à 28 min. Cela ne démontre pas une propagation ultérieure. |
| Activation forcée | Le maximum entre la commande du pulse et la réponse des récepteurs court-circuitait la désensibilisation pendant l’impulsion. La production normalisée par `q_s/k_t` rendait aussi l’amplitude extérieure peu informative sur `q_s` pris isolément. |
| Densité | 8 000 cellules demandées, 4 614 placées le 7 juin. La distance minimale de 12 µm, les essais limités et le placement successif des populations modifiaient l’effectif et leur proportion. La vérification des voisins omettait les voisins à travers les bords. |
| Espace et mouvement | Les sources étaient rabattues au bord d’une grille où la diffusion était périodique. Le gradient était calculé après transposition puis lu avec les indices initiaux. Son orientation pouvait être erronée. La normalisation donnait un poids important même aux gradients minuscules. |
| Coût | Pour 600 min, 600 000 pas externes, 7 sous-pas pour chacun des deux champs, conversions entre objets, NumPy et PyTorch, recopie des états à chaque pas et rendu détaillé de chaque cellule. Le choix CUDA ou CPU utilisait le CPU du M2. |

## Cinétique retenue

Le nouveau moteur reprend [Vidal-Henriquez et Gholami, équations 1 et tableau 1](https://arxiv.org/pdf/1812.08061), [article publié en 2019](https://www.nature.com/articles/s41598-019-40373-4). Chaque cellule adapte ses récepteurs, synthétise et exporte du cAMP. Une faible synthèse basale vient de la loi d’activation. Les cellules ont toutes les mêmes paramètres biochimiques. Leur environnement local détermine si elles initient ou relaient un signal.

On note $r$ la fraction de récepteurs sensibles, $b$ et $g$ les concentrations intra- et extracellulaire divisées par $K_R=100$ nM. Le signal lu par une cellule est la moyenne sur sa surface. Les équations sont exprimées en minutes.

$$
\begin{aligned}
\dot r &= k_1\left[\frac{10+0.925g}{1+10g}(1-r)-\frac{1+18.5g}{1+g}r\right],\\
Y &= \frac{rg}{1+g},\\
\dot b &= 3000\sigma\frac{10^{-4}+Y^2}{0.2575+Y^2}-(k_i+k_t)b,\\
\partial_t g &= D\nabla^2g-k_e g+\frac{k_t}{h}\left(\frac{10}{\Delta x}\right)^2\sum_i w_i b_i.
\end{aligned}
$$

Le poids $w_i$ est la fraction de l’empreinte de 10 × 10 µm de la cellule $i$ dans la maille. Les poids d’une cellule somment à un. Le facteur de surface maintient la sécrétion totale lors du raffinement. Le domaine carré de 1 mm de côté est périodique.

| Paramètre | Valeur | Justification |
| --- | ---: | --- |
| $D$ | 24 000 µm²/min | 0,024 mm²/min dans le modèle spatial publié. Ce coefficient est distinct de la vitesse d’un front. |
| $k_1$ et $k_2$ | 0,036 et 0,666 min⁻¹ | Valeurs numériques du [tableau II de Martiel et Goldbeter (1987)](https://utc.ulb.be/ARTICLES/1987_Martiel_Biophys_J.pdf#page=7), avec $k_2/k_1=18,5$. La version spatiale utilise plutôt 0,09 et 1,665. |
| $k_i$, $k_t$, $\sigma$, $h$ | 1,7, 0,9, 0,55 min⁻¹ et 5 | Dégradation intracellulaire, export, activité de synthèse et rapport de volumes, repris du modèle spatial. Le rapport de volumes est effectif et dépend du dispositif. |
| $k_e$ | 3,6 min⁻¹ | Valeur sélectionnée par comparaison à 15 min. Elle regroupe la dégradation extracellulaire dans un taux constant. On ne prédit donc plus un champ de PDE indépendant. |
| Nombre et géométrie | 4 600 cellules, rayon 160 µm | Effectif proche du placement observé en juin. Le disque central contient 650 des 812 sites possibles et le reste du domaine est occupé à 43 %. C’est une condition initiale choisie, sans agrégat prédit ni type pionnier prescrit. |

Le modèle est une combinaison explicite de choix publiés et ajustés. [L’étude du modèle spatial sous flux](https://doi.org/10.1088/1367-2630/17/6/063007) précise que les cinétiques rapides ont été choisies pour obtenir des périodes d’environ 5 min. Revenir aux constantes plus lentes du modèle initial a ici un effet fort. À $k_e=3,6$, passer de $k_1=0,036$ à $0,09$ ramène la période de 14,85 à 6,02 min pour la même géométrie.

## Évaluation des paramètres

Le script [calibrer.py](../calibrer.py) utilise 150 minutes par essai et conserve $k_1=0,036$. Les valeurs suivantes résument les tirages 42, 3, 7 et 10. Chaque période est la médiane des intervalles entre montées à mi-hauteur après le premier pic. Le score est l’erreur absolue moyenne à 15 min sous condition d’au moins trois fronts radiaux par placement.

| $k_e$ (min⁻¹) | Période moyenne (min) | Erreur absolue moyenne (min) |
| ---: | ---: | ---: |
| 3,40 | 14,15 | 0,85 |
| 3,50 | 14,59 | 0,41 |
| 3,55 | 14,81 | 0,22 |
| **3,60** | **15,03** | **0,21** |
| 3,65 | 15,26 | 0,26 |
| 3,70 | 15,50 | 0,50 |
| 3,80 | 16,02 | 1,02 |
| 4,20 | 19,06 | 4,06 |

La différence entre 3,55 et 3,60 est trop faible pour attribuer une précision biologique à ce choix. Sur les graines 100 à 107, réservées au contrôle, la période moyenne est de 15,01 min et l’erreur absolue moyenne de 0,21 min. Les huit simulations donnent chacune huit fronts analysables. Leur vitesse apparente moyenne est de 350 µm/min. Les pics moyens sur la seconde moitié atteignent 815 nM au centre et 554 nM en périphérie. **Vitesse et amplitude sont des prédictions à vérifier**. La période seule ne sépare pas les effets de la densité, du volume, de la synthèse, du transport et de la dégradation.

## Oscillations, propagation et relais

[ondes.py](ondes.py) échantillonne le champ toutes les 0,1 min dans douze anneaux de 40 µm de largeur. La proéminence minimale de 5 nM est un critère d’analyse. Aucun intervalle cible ne contraint la détection. À chaque montée centrale intérieure à la série, on associe la montée la plus proche sur les autres anneaux dans une fenêtre d’un demi-cycle. La vitesse est l’inverse de la pente du temps d’arrivée en fonction du rayon entre 180 et 420 µm. Il faut une pente positive, un décalage d’au moins deux échantillons sur cette plage, un retard périphérique positif et $R^2≥0,9$. Le retard centre-périphérie est mesuré séparément de 20 à 460 µm.

Cette mesure suppose un foyer central et ne détecte pas fiablement une spirale ou un foyer décentré. Une géométrie radiale peut aussi résulter d’une diffusion passive. Les témoins ci-dessous utilisent la graine 42.

| Essai | Période centrale | Interprétation |
| --- | ---: | --- |
| Référence, 120 min | 14,85 min | 8 pics, 6 fronts intérieurs, retard de 0,96 min et vitesse apparente de 352 µm/min. |
| Seul le foyer sécrète | 26,03 min | La diffusion produit encore un décalage, mais le pic périphérique tombe de 552 à 6,6 nM. L’émission des cellules périphériques amplifie le signal et modifie la dynamique du centre. |
| Sans synthèse | Indétectable | Aucun pic, le champ reste nul. |
| Sans diffusion | 7,93 min | Des oscillations locales demeurent, sans front radial détecté. |
| Placement uniforme, 240 min | 36,75 min | Pas de propagation radiale confirmée depuis le centre. La période dépend fortement de l’hétérogénéité initiale. |
| 8 000 cellules uniformes | 9,56 min | Pas de propagation radiale confirmée. Augmenter l’effectif change le régime. |
| Cellules mobiles, 600 min | 14,49 min | 41 pics et 39 fronts intérieurs. La motilité reste exploratoire. |

## Calcul, mouvement et vérifications

Le solveur utilise des tableaux NumPy et une matrice creuse pour coupler cellules et grilles. Deux demi-pas cellulaires entourent un pas de champ. La transformée de Fourier applique l’évolution exacte du Laplacien discret périodique avec dégradation et source constante pendant ce pas. Cela supprime la contrainte de stabilité de la diffusion explicite. L’erreur de couplage et la résolution de la cinétique restent à contrôler.

| Maille (µm) | Pas (min) | Période (min) | Vitesse apparente (µm/min) |
| ---: | ---: | ---: | ---: |
| 10 | 0,05 | 14,846 | 351,7 |
| 10 | 0,025 | 14,824 | 353,5 |
| 5 | 0,05 | 14,871 | 350,8 |
| 5 | 0,025 | 14,849 | 352,5 |
| 2 | 0,05 | 14,878 | 350,9 |

Même placement, 120 min sauf 90 min à 2 µm. Les décimales servent ici à comparer les discrétisations. Les [tests automatisés](../test_simulation.py) vérifient aussi la conservation des poids aux bords, la symétrie des forces, un signal synchrone et une onde synthétique de période 11 min.

Le mode mobile conserve attraction, répulsion et deux classes de vitesses. La direction suit une marche persistante biaisée vers le gradient lors d’une hausse du signal. Le contraste de liaison est estimé sur un diamètre cellulaire, avec différences centrées périodiques. Les vitesses de 0,7 et 0,5 µm/min viennent du script antérieur. Le bruit, le gain de réorientation et ces vitesses ne sont pas ajustés aux trajectoires. Le mode fixe isole la signalisation avant de réintroduire ce couplage.

### Mesures sur Apple M2, 16 Go

Temps muraux d’un lancement, imports, écriture et figures compris. Les résultats varient selon la charge de la machine.

| Calcul | Temps |
| --- | ---: |
| 120 min avec grilles, six états cellulaires et deux figures, environ 50 Mo | 2,47 s |
| 600 min, fixe, sorties légères | 4,85 s |
| 600 min, mobile, sorties légères | 27,40 s |

La boucle antérieure a pris 3,76 s sur 249 pas de 0,001 min, sans rendu, avec 4 577 cellules placées et des mailles de 2 µm. Les équations, le pas, la grille, la motilité et la quantité de sorties ont changé. Ces temps ne permettent pas d’attribuer un facteur d’accélération au seul changement d’implémentation.

## Cas d’un tapis confluent

L’option `--confluent` remplit tous les sites, y compris au centre. La densité de 10 000 cellules/mm² découle du choix d’une empreinte carrée de 100 µm². Elle ne constitue pas une mesure de la densité expérimentale à confluence.

Sur 1 000 × 1 000 µm, avec 10 000 cellules immobiles et les mêmes états initiaux, le système périodique est spatialement uniforme si toutes les cellules ont la même activité. Pour $\sigma=0,55$ min⁻¹, le calcul sur 120 min donne une période de 7,93 min, sans front. Une variation temporelle sur tout le champ ne suffit donc pas à établir une propagation.

Une deuxième simulation explore un contraste de synthèse à densité constante. L’activité de référence de 0,55 min⁻¹ est pondérée par les fractions de sites occupés dans la géométrie précédente. Cela donne $0,55 × 0,80 = 0,44$ min⁻¹ dans le disque de rayon 160 µm et $0,55 × 0,43 = 0,2365$ min⁻¹ à l’extérieur. L’objectif est de conserver approximativement la capacité de synthèse moyenne par unité de surface de chaque zone. Une modification de l’activité intracellulaire ne reproduit pas toutes les conséquences d’un changement de densité.

Ce scénario donne 15,16 min et six fronts mesurables sur 120 min, à une vitesse apparente de 350 µm/min. Le contraste spatial est fixé au départ, sans périodicité imposée. L’activité reste attachée aux cellules si elles bougent. Ce scénario constitue une hypothèse distincte du calibrage à 4 600 cellules. Les résultats des huit tirages de contrôle ne s’y appliquent pas.

## Portée de la comparaison

Avant de transposer ce réglage à une expérience, la mesure la plus discriminante est la densité spatiale au début de la signalisation, ainsi que l’identité du signal mesuré. Une série temporelle de fluorescence intracellulaire doit être comparée à $b$ avec la réponse du capteur, une mesure extracellulaire à $g$. Les trajectoires seules ne mesurent directement ni l’un ni l’autre. Des temps d’arrivée en plusieurs points, une largeur de pic et une amplitude permettraient de départager les paramètres compatibles avec 15 min.
