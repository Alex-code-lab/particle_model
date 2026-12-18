# Vagues de cAMP avant agrégation

[À faire · Placement aléatoire, populations, remplissage et validation](à%20faire.md)

[simuler_vagues_camp_2d.py](simuler_vagues_camp_2d.py) simule une population de *Dictyostelium* déjà compétente pour le relais. Le modèle vise une période proche de 15 minutes en début de signalisation collective. Le départ de la simulation ne correspond pas au retrait de nourriture.

Le scénario actuel de l’**étape 3** couple migration cellulaire et relais du cAMP. Sur huit tirages de 150 minutes, la moyenne des intervalles médians entre réponses étendues est de **14,82 min** sur le tapis mobile et de **14,99 min** sur le tapis fixe. Les paramètres de motilité restent exploratoires. [L’analyse de la migration](analyse/tapis_mobile.md) détaille les hypothèses et les témoins.

## Comprendre les réglages avant de lancer

Exécuter `python simuler_vagues_camp_2d.py --etape3 --resume` pour voir les valeurs effectives sans calculer la simulation. Les premières valeurs de `Params` correspondent au scénario historique. Les étapes 2 et 3 utilisent les réglages de `TAPIS` et `TAPIS_MOBILE`.

| Question | Réglage du tapis mobile |
| --- | --- |
| Combien de cellules ? | `--taille 1000` donne un carré de 1 mm de côté, avec 100 × 100 cellules au départ. |
| Où mesure-t-on le cAMP ? | Le modèle découpe le milieu en carrés appelés mailles. Avec `dx = 10`, il calcule 10 000 concentrations. Avec `dx = 5`, il en calcule 40 000 pour les mêmes 10 000 cellules. |
| Qui commence ? | Sans `--depart`, une cellule est tirée au hasard à chaque tentative. Avec `--taux 1`, il y a en moyenne une tentative par minute sur 1 mm². Chaque tentative dure 30 s. |
| Comment choisir les initiatrices ? | `--depart 0` supprime les tentatives. `--depart 3` active trois voisines à 60, 69 et 78 secondes puis arrête les tentatives. Les autres cellules peuvent toujours relayer le signal. |
| Comment retrouver le film de deux heures simulées ? | Ajouter `--duree 120 --seed 42 --video`. |

## Lancement sur le Mac

Depuis la racine du dépôt, utiliser l’environnement Conda existant.

```bash
conda activate particle_model
python simuler_vagues_camp_2d.py --etape3 --video
```

Le calcul utilise NumPy et SciPy sur le processeur. Matplotlib crée les figures. Le notebook requiert aussi pandas et Jupyter. La cinétique commune se trouve dans [biochimie.py](biochimie.py) et les paramètres spatiaux dans `Params` au début du script 2D. La graine par défaut est 42.

## Étape 1 · Biochimie d’une cellule

```bash
python biochimie_0d.py
```

Ouvrir `biochimie.png` dans le dossier daté indiqué sous `../simulations/temoins/`. La ligne du haut montre la réponse au cAMP imposé, l’adaptation et la récupération après lavage. Celle du bas montre ce qui change quand la cellule peut être stimulée par sa propre sécrétion. Les courbes sont disponibles en CSV et les paramètres et mesures dans `bilan.json`.

Le [diagnostic 0D](analyse/biochimie.md) compare la cinétique de référence du tapis confluent hors foyer et une variante expérimentale. La variante récupère 50 % de sa réponse en 3,48 min après lavage à la suite d’une stimulation à 10 nM. Elle répond moins fortement aux petits apports.

## Étape 2 · Tapis confluent immobile

`--etape2` remplit les 10 000 sites du carré de 1 mm de côté. Le premier départ est aléatoire. Une cellule tente de s’activer pendant 30 s, avec en moyenne une tentative par minute sur 1 mm². La réponse dépend de son état de récupération. Le relais puis la dégradation du cAMP déterminent si une vague traverse le tapis. Aucune période n’est imposée.

| Expérience | Commande |
| --- | --- |
| Revoir 120 min de simulation | `python simuler_vagues_camp_2d.py --etape2 --video` |
| Voir les anneaux sur 3 mm de côté, environ une tentative par minute sur tout le domaine | `python simuler_vagues_camp_2d.py --etape2 --taille 3000 --taux 0.12 --duree 45 --video --fps 8` |
| Un seul départ au centre, avec 0, 1, 2 ou 3 cellules | `python simuler_vagues_camp_2d.py --etape2 --depart 1 --duree 45` |
| Même tirage, réponse au cAMP coupée | `python simuler_vagues_camp_2d.py --etape2 --sans-relais` |
| Changer le tirage et le taux par mm² et par minute | `python simuler_vagues_camp_2d.py --etape2 --seed 101 --taux 0.5` |
| Refaire le réglage et les huit contrôles indépendants | `python calibrer.py --etape2` |

Ouvrir `evolution/camp.mp4`, `vagues.png` et `front.png`. Les fichiers `initiations.csv` et `episodes.csv` distinguent les tentatives individuelles des réponses collectives. Pour chaque épisode terminé, les coordonnées indiquent le premier franchissement local de 20 nM, pas nécessairement la cellule initiatrice. Les départs, la mesure de période et les témoins sont décrits dans [l’analyse de l’étape 2](analyse/tapis_immobile.md).

## Étape 3 · Migration et rétroaction sur le cAMP

`--etape3` reprend la biochimie et les départs de l’étape 2. Les cellules se déplacent dès le début. Elles changent de direction sous l’effet du gradient pendant la montée du cAMP et interagissent par répulsion et adhésion. Chaque cellule transporte son état biochimique et sécrète à sa nouvelle position. La confluence est imposée uniquement au départ.

| Expérience | Commande |
| --- | --- |
| Film synchronisé du cAMP, des trajectoires et de la densité | `python simuler_vagues_camp_2d.py --etape3 --video` |
| Même tirage avec marche et contacts seuls | `python simuler_vagues_camp_2d.py --etape3 --sans-chimiotaxie --leger` |
| Réduire l’effet de la densité sur le dépôt de cAMP | `python simuler_vagues_camp_2d.py --etape3 --compenser-densite --leger` |
| Une seule vague, images tous les 6 s | `python simuler_vagues_camp_2d.py --etape3 --depart 1 --duree 8 --images` |
| Modifier les vitesses de marche et de dérive maximale en µm/min | `python simuler_vagues_camp_2d.py --etape3 --vitesse-libre 2 --vitesse-chimio 4` |
| Refaire les 32 comparaisons et le graphique | `python -m analyse.comparer_migration` |

Avec `--etape3 --video`, ouvrir `evolution/camp.mp4` pour voir les quatre volets. Les trois premiers montrent tout le domaine avec le cAMP, les positions de toutes les cellules et la densité relative au départ (échelle de −20 % à +20 %). Le cadre blanc délimite le zoom central de 140 × 140 µm du quatrième volet. Le fichier `evolution/zoom.mp4` montre cette même zone en grand, aux mêmes instants. Les traces jaunes représentent les deux dernières minutes. Les deux courbes suivent les moyennes du cAMP externe et de la vitesse cellulaire. [L’analyse du tapis mobile](analyse/tapis_mobile.md) explique les mesures et leurs limites.

## Scénario de référence et contrôles

Sans `--etape2` ni `--etape3`, le script conserve la géométrie à densité accrue au centre et la cinétique de référence. Sur huit placements de contrôle, la moyenne des périodes médianes au centre est de **15,01 min**. Ce scénario et l’ancien mode `--mobile` sont détaillés dans [l’analyse initiale du modèle 2D](analyse/modele.md).

| Expérience | Commande |
| --- | --- |
| 120 min, champs et figures | `python simuler_vagues_camp_2d.py` |
| 600 min, sorties légères | `python simuler_vagues_camp_2d.py --duree 600 --leger` |
| Cellules mobiles | `python simuler_vagues_camp_2d.py --mobile` |
| Répartition uniforme au départ | `python simuler_vagues_camp_2d.py --rayon 0 --duree 240` |
| Seul le foyer initial sécrète | `python simuler_vagues_camp_2d.py --sans-relais` |
| Autre tirage et autre dégradation | `python simuler_vagues_camp_2d.py --seed 101 --ke 3.8` |
| Refaire le réglage de la dégradation sur 15 min | `python calibrer.py --cible 15` |
| Contrôles numériques | `python -m unittest -v` |

## Tapis confluent et images

Le côté du domaine se fixe avec `--taille` en µm, par multiples de 10. Dans cette discrétisation, un tapis confluent remplit chaque site carré de 10 × 10 µm. Pour un côté $L$, l’effectif vaut $N=(L/10)^2$. Un domaine de 1 000 µm contient donc 10 000 cellules, et un domaine de 680 µm en contient 4 624. Le calcul utilise une empreinte conventionnelle de 100 µm² par cellule. Si l’aire moyenne mesurée vaut $A$, l’estimation géométrique du côté devient $\sqrt{N A}$.

Pour enregistrer un tapis confluent avec une activité de synthèse accrue au centre, lancer

```bash
python simuler_vagues_camp_2d.py --taille 1000 --confluent --sigma 0.2365 --sigma-centre 0.44 --images --video
```

Le disque initial a un rayon de 16 % du côté, réglable avec `--rayon`. [L’analyse du modèle](analyse/modele.md) détaille les hypothèses du foyer. Pour le témoin homogène, retirer les deux options de synthèse. À confluence, `--occupation` ne peut plus créer un contraste de densité. Les cellules restent fixes par défaut. Avec `--mobile`, la confluence est garantie seulement à l’initialisation.

Sans `--confluent`, le nombre par défaut correspond à 46 % des sites. On peut le fixer par `--cellules`. Avec `--confluent` et un effectif seul, celui-ci doit être un carré parfait pour que le programme en déduise le côté.

### Revoir la dynamique

- `--images` produit `evolution/images/camp_000000.png`, puis une série numérotée. `evolution/images.csv` associe chaque numéro à l’itération et au temps simulé.
- `--video` produit `evolution/camp.mp4` en H.264, sans nécessiter les PNG. L’export utilise Pillow pour les images et FFmpeg pour la vidéo.
- Par défaut, une image toutes les 0,1 min simulées et 12 images/s donnent environ 100 secondes de vidéo pour 120 minutes simulées. `--pas-image 0.2 --fps 15` conserve une grille sur deux et modifie la vitesse de lecture.
- La palette reste fixe pendant le film. Elle va de zéro au maximum global arrondi à la centaine supérieure en nM. Utiliser par exemple `--max-nm 1500` pour comparer plusieurs films sur la même échelle. Les valeurs au-dessus du plafond sont saturées à l’affichage.

Les exports utilisent les grilles sauvegardées, donc retirer `--leger`. Pour exporter à nouveau sans recalculer la simulation, remplacer le chemin ci-dessous par celui du dossier daté. Un nouvel export crée un dossier distinct.

```bash
python -m analyse.exporter ../simulations/simu_AAAA-MM-JJ_HH-MM-SS --video --fps 24
```

## Lire les résultats

Chaque lancement écrit dans un nouveau dossier daté sous `../simulations/`, à côté du dépôt. La figure `front.png` nécessite les champs et montre le front le mieux ajusté à l’étape 2 ou la deuxième montée centrale dans le scénario de référence.

| Sortie | Contenu |
| --- | --- |
| `simulation_parameters.txt` | Paramètres, graine et options |
| `bilan.json` | Mesures de période, de propagation et d’amplitude selon le scénario |
| `initiations.csv` et `episodes.csv` | Tentatives avec leur position au moment du départ et premières arrivées spatiales aux étapes 2 et 3 |
| `mouvement.csv` | Vitesse, statistiques de déplacement sur les fronts montants et variation spatiale de densité à chaque pas mécanique de l’étape 3 |
| `positions/cellules_*.npz` | Étape 3, tableau `xy` en µm par identifiant de cellule et carte `densite` lissée à chaque temps du champ |
| `profils_nM.csv` | Moyennes du cAMP extracellulaire dans douze anneaux, en nM, pour le scénario de référence |
| `field_diagnostics.csv` | Statistiques globales des concentrations en mol/L et des récepteurs |
| `fields/camp_*.npy` et `field_times.csv` | Grilles de cAMP en mol/L toutes les 0,1 min et correspondance entre itérations et temps |
| `simulation_data.csv` | Positions et états intracellulaires à six instants, ou à chaque échantillon avec `--trajectoires` |

`--leger` omet les grilles, la figure détaillée et les positions. `--trajectoires` réactive les positions à chaque échantillon, y compris en mode léger, et peut fortement alourdir les sorties.

[Le notebook d’analyse](analyse/vagues_camp.ipynb) sélectionne la dernière simulation avec champs et cellules. Définir `RUN_NAME` pour ouvrir un autre dossier, notamment `simu_2026-06-07_09-04-32`. Les anciens essais [0D](modeles_reduits/oscillations_0d.ipynb) et [1D](modeles_reduits/propagation_1d.py) utilisent leurs propres lois de stimulation et de relais.

[calibrer.py](calibrer.py) produit un CSV daté sous `../simulations/`. Il classe les valeurs de `k_e` testées et vérifie la meilleure sur huit nouveaux placements. Il ne modifie pas les paramètres du simulateur. La cible intervient uniquement dans la comparaison des résultats.

L’ancien moteur PyTorch, sa PDE dynamique et la reprise de ses fichiers pickle restent disponibles au commit `bd3a34d`. Les fichiers de reprise des deux modèles ne sont pas interchangeables. Le nouveau moteur repart des paramètres et de la graine.
