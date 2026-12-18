# À faire · Vagues de cAMP et motilité

## Priotirté 0 . Le front d'onde est peut petre trop épais, trop large. 
Notamment, il semble que le front d'onde soit trop large empéchant des formes de front d'onde typique en spirales ect. Je veux justement qu'on puisse retrouver ces spirales.  Peut être également sera t'il nécessaire d'ajouter plus de cellules initiale. 

## Priorité 1 · Retrouver la liberté de placement et de mélange

Les étapes 2 et 3 commencent sur une grille remplie à 100 %, avec une seule population. Les **tentatives d’émission** sont aléatoires, les **positions initiales** sont régulières. Le scénario de référence permet encore de tirer au hasard des sites avec `--rayon 0 --cellules N`. Son option `--occupation` règle seulement le disque central. L’ancien mode `--mobile` conserve deux vitesses réparties à parts égales.

Le commit `bd3a34d` de [simuler_vagues_camp_2d.py](simuler_vagues_camp_2d.py) contient le placement aléatoire avec distance minimale et les paramètres des deux populations. La répartition y était définie dans le code par `pop1 = N_CELLS // 2` et `pop2 = N_CELLS - pop1`.

- [ ] Proposer aux étapes 2 et 3 un placement initial aléatoire reproductible, avec contrôle des distances entre cellules, y compris à travers les bords périodiques. Conserver la grille régulière comme témoin.
- [ ] Régler le taux de remplissage global indépendamment de la taille du domaine. Distinguer la fraction de sites occupés de la surface réellement couverte si les cellules se chevauchent.
- [ ] Permettre une ou deux populations, avec une proportion réglable de 0 à 100 %. Tirer les types au hasard parmi les cellules placées et conserver leur identité pendant la migration.
- [ ] Définir séparément la vitesse moyenne, sa dispersion, le bruit, la persistance, le temps de réorientation et la sensibilité au cAMP. Garder la possibilité de partager la même biochimie et de tester ensuite des différences de synthèse ou de relais.
- [ ] Distinguer le type cellulaire du rôle d’initiatrice. Une tentative spontanée doit pouvoir concerner l’une ou l’autre population.
- [ ] Enregistrer les proportions, effectifs et remplissages demandés et obtenus. Signaler un placement impossible. Afficher les types par couleur et enregistrer le type avec les trajectoires.

**Cas de contrôle** · Sur 1 mm² avec 10 000 sites, 60 % de remplissage et un mélange 70/30 doivent donner 6 000 cellules, dont 4 200 du premier type et 1 800 du second. Vérifier aussi les mélanges purs, deux types identiques et le retour au tapis homogène actuel.

## Priorité 2 · Mesurer ce qui change

- [ ] À remplissage constant, faire varier les proportions. Puis, à proportions constantes, faire varier le remplissage. Comparer plusieurs graines en conservant les mêmes paramètres biochimiques.
- [ ] Comparer la période, le nombre de vagues relayées, la vitesse des fronts et la migration vers la source pour chaque population. Préciser si le taux de tentatives est fixé par cellule ou par unité de surface.
- [ ] Calibrer la marche, la persistance et la réponse au gradient sur les trajectoires expérimentales à densité et stade de famine comparables.
- [ ] Comparer les simulations aux courbes expérimentales de cAMP en distinguant signal interne et externe. Vérifier amplitude, largeur des pics et évolution de la période. Les 15 min restent une cible issue de la littérature.

## Priorité 3 · Étendre l’analyse spatiale

- [ ] Détecter les foyers persistants, fronts multiples, collisions et spirales que le critère radial actuel peut manquer.
- [ ] Étudier le passage des premières oscillations à l’agrégation et la variation de fréquence pendant la famine.

Repères du projet · [Biochimie](analyse/biochimie.md) · [Tapis fixe](analyse/tapis_immobile.md) · [Tapis mobile](analyse/tapis_mobile.md)
