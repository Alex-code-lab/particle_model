# Étape 3 · Les vagues de cAMP et la migration se modifient mutuellement

Avec le réglage exploratoire retenu, les cellules se déplacent vers les concentrations croissantes de cAMP au passage du front. La répartition cellulaire devient plus hétérogène. La période collective reste proche de 15 min. L’écart de période entre tapis fixe et mobile change de signe selon le tirage.

## Expériences

Depuis la racine du dépôt, dans l’environnement Conda `particle_model`, lancer

```bash
python simuler_vagues_camp_2d.py --etape3 --video
python simuler_vagues_camp_2d.py --etape3 --depart 1 --duree 8 --images
python simuler_vagues_camp_2d.py --etape3 --depart 1 --duree 8 --sans-chimiotaxie
python -m analyse.comparer_migration --processus 3
python -m unittest
```

[Le moteur 2D](../simuler_vagues_camp_2d.py) conserve les constantes de [l’étape 2](tapis_immobile.md), y compris la dégradation de 7,6 min⁻¹ et le taux de tentatives de 1 par mm² et par minute. Les 10 000 cellules commencent sur la grille de 1 mm de côté. Leurs identifiants sont stables. La confluence initiale peut évoluer localement.

Pour une même graine, les temps de tentative et les identifiants des cellules sont identiques dans les quatre conditions. Les positions des départs évoluent avec les cellules. La marche aléatoire utilise un générateur distinct, partagé à l’identique entre conditions mobiles. Les nouvelles positions servent à la fois à lire le signal et à répartir les sécrétions selon la surface de chaque cellule dans chaque maille. Les quantités exportées par les voisines s’additionnent. Les stocks internes et la sensibilité restent attachés aux cellules. Les frontières sont périodiques.

## Loi de mouvement

[Le module de motilité](../motilite.py) additionne trois contributions à la vitesse. Les paramètres mécaniques et les vitesses sont des hypothèses de simulation. Ils restent à calibrer sur des trajectoires mesurées à la même densité et au même stade de famine.

1. **Marche persistante.** La cellule avance à 2 µm/min avant contacts. Son orientation diffuse avec un temps de persistance de 1 min.
2. **Chimiotaxie.** Le signal spatial est la différence d’occupation estimée sur un diamètre de 10 µm, $u = 10\,\mu\mathrm{m}\,\nabla[C/(30\,\mathrm{nM}+C)]$. Les dérivées sont périodiques et moyennées sur l’empreinte de chaque cellule. Si la concentration locale augmente depuis la dernière observation de la cellule, la dérive cible vaut $4u/\sqrt{0{,}02^2+\|u\|^2}$ en µm/min. Sinon, sa cible est nulle. La dérive rejoint la cible avec un temps de relaxation de 0,3 min. Cela évite de réorienter immédiatement la cellule dans le sens opposé derrière la vague. La réponse préférentielle au front montant et la persistance s’inspirent de [Nakajima et coll. (2014)](https://www.nature.com/articles/ncomms6367) et des [mesures de mémoire directionnelle dans des vagues de cAMP](https://pmc.ncbi.nlm.nih.gov/articles/PMC4210025/). Le modèle ne reproduit pas toute la dépendance expérimentale à la vitesse des vagues.
3. **Contacts.** Pour une distance $d$ en µm, les deux cellules reçoivent des vitesses opposées. La répulsion vaut $3(10-d)$ µm/min en dessous de 10 µm. Entre 10 et 12 µm, l’adhésion vaut $0{,}25(d-10)(12-d)$ µm/min. Au-delà, les cellules n’interagissent plus mécaniquement. Les contacts sont souples et autorisent un recouvrement partiel. Le modèle ne résout ni la déformation des cellules ni des contours jointifs.

La marche commence dès le début du calcul. Les cellules sont déjà compétentes pour le relais. Ce choix ne permet pas de dater le début de la migration après le retrait de nourriture.

## Vérifier la direction de la migration

Pour le départ unique à 1 min, la cellule centrale déclenche une vague. On retient les cellules initialement situées entre 100 et 400 µm de sa position initiale et on projette leur déplacement net sur la direction initiale de cette source. À 5 min, la moyenne vaut **+2,22 µm** avec chimiotaxie et **−0,05 µm** pour la marche avec contacts seuls, avec la graine 42. Cet essai vérifie le sens du mouvement indépendamment de la mesure de période.

Dans les essais à départs multiples, on projette la vitesse effective, après contacts, sur le gradient local. La mesure retient les observations sur les montées avec au moins 10 nM externes et un contraste d’occupation d’au moins 0,005. Ces deux critères servent uniquement au diagnostic. La moyenne sur le front peut être supérieure à la vitesse moyenne sur tout le film, qui inclut les phases de repos.

Le fichier `mouvement.csv` indique les temps, les vitesses et les sommes nécessaires aux moyennes pondérées. Diviser la somme de `somme_projection_um_min` par celle de `n_front` donne la vitesse projetée sur le front. En divisant plutôt par la somme de `somme_vitesse_front_um_min`, on obtient l’indice directionnel. La distance parcourue additionne les longueurs de tous les pas. Le déplacement net additionne d’abord les vecteurs avant de calculer la norme, sans saut aux frontières.

## Comparaison sur huit tirages

[Le script de comparaison](comparer_migration.py) simule 150 min pour les graines 100 à 107 dans chaque condition. Il écrit le CSV et le graphique `migration_*.png` sous `../simulations/`. La détection des épisodes, leur couverture et les critères de propagation sont ceux de [l’étape 2](tapis_immobile.md#mesurer-un-front-qui-change-dorigine). Les statistiques ci-dessous sont les moyennes des résultats par tirage, sauf le nombre cumulé de fronts radiaux. Chaque tirage donne dix réponses étendues.

| Condition | Intervalle médian moyen | Fronts radiaux sur 80 épisodes | Vitesse projetée sur les montées | Variation spatiale de densité |
| --- | ---: | ---: | ---: | ---: |
| Fixe | 14,99 min | 48 | — | 0 % |
| Marche et contacts | 15,00 min | 48 | −0,001 µm/min | 2,32 % |
| Couplage complet | **14,82 min** | **54** | **2,33 µm/min** | **5,18 %** |
| Densité compensée | 14,99 min | 50 | 2,31 µm/min | 4,19 % |

La densité est la somme des poids de recouvrement, rapportée à la densité initiale. Un filtre gaussien périodique d’écart-type 25 µm réduit les variations à l’échelle d’une cellule pour la mesure. La moyenne spatiale vaut 1. Le coefficient de variation est donc égal à l’écart-type spatial. Le tableau donne sa moyenne temporelle puis sa moyenne entre tirages.

Le couplage complet dépose directement le cAMP à la position des cellules. Le témoin `--compenser-densite` divise la source locale par la densité lissée et rétablit ensuite le flux total du pas. Cette intervention atténue le poids des régions denses dans le champ chimique. Elle conserve les mouvements et ne force pas les cellules à se répartir uniformément. Elle ne représente pas un mécanisme moléculaire supplémentaire.

Le couplage complet raccourcit l’intervalle médian dans cinq tirages sur huit et l’allonge dans les trois autres. L’écart moyen par rapport au tapis fixe vaut −0,17 min, avec des écarts allant de −0,61 à +0,13 min. L’effet sur la période reste modeste et variable. La vitesse projetée, l’hétérogénéité spatiale et le retour de la période vers 15 min dans le témoin compensé justifient d’étudier le rôle de la redistribution locale. Ces simulations ne démontrent ni un raccourcissement systématique de la période ni la formation d’un agrégat stable.

## Sensibilité et précision

- À la graine 42 sur 120 min, la dérive maximale de 4 µm/min donne 8 réponses étendues, dont 3 radiales, espacées de 14,91 min en médiane. La vitesse moyenne de déplacement vaut 1,34 µm/min et la vitesse apparente médiane des fronts vaut 446 µm/min.
- Une dérive maximale de 10 µm/min donne 13,52 min et produit de fortes compressions. Le réglage de 4 µm/min est un essai plus modéré, choisi après cette exploration. Les constantes chimiques sont restées fixes. Le choix de vitesse a donc une influence sur le résultat et la proximité de 15 min ne valide pas cette vitesse.
- En divisant par deux le pas biochimique et la maille, on passe de 14,91 à 14,80 min, avec huit réponses. La vitesse projetée passe de 2,30 à 2,29 µm/min. Les vitesses apparentes des fronts changent davantage, de 446 à 480 µm/min. Avec un pas mécanique de 0,05 min au lieu de 0,1 min, on obtient 15,09 min et 2,29 µm/min. Ce dernier essai modifie aussi les incréments de bruit de la marche.
- Sur le Mac du projet, 120 min ont demandé environ 11 s de simulation et d’enregistrement, hors figures et encodage vidéo. Les champs et les positions sont sauvegardés tous les 0,1 min. Un lancement complet avec vidéo occupe environ 180 Mo. L’option `--leger` conserve les diagnostics et omet les grilles et positions détaillées.

