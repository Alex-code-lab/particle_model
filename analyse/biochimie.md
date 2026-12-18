# Étape 1 · Réponse d’une cellule au cAMP

**Une stimulation externe déclenche une synthèse et une sécrétion de cAMP. La réponse s’atténue puis récupère progressivement.** La cinétique 2D initiale s’adapte trop peu à 10 nM maintenus. Une variante corrige ce point et réduit en même temps l’amplification des petits apports. C’est le compromis à vérifier avant de simuler les départs de vagues.

## Reproduire les essais

Depuis la racine du dépôt, dans l’environnement Conda `particle_model`, lancer

```bash
python biochimie_0d.py
python biochimie_0d.py --dt 0.005
python -m unittest -v
```

[Le script](../biochimie_0d.py) produit une figure, un bilan JSON et cinq CSV par réglage dans un dossier distinct sous `../simulations/temoins/`. Chaque expérience commence avec une cellule compétente pour le relais. Il n’y a ni déplacement, ni diffusion spatiale, ni bruit, ni signal périodique. Les deux stimulations servent uniquement à mesurer la récupération.

## Quelle régulation change ?

La [cinétique commune](../biochimie.py) conserve les variables et la synthèse décrites dans [le modèle 2D](modele.md#cinétique-retenue). La fraction sensible $r$ diminue sous stimulation prolongée. La sécrétion dépend du stock interne, qui peut encore se vider après la baisse de la synthèse. La dégradation extracellulaire permet ensuite au signal de retomber.

On distingue la concentration externe $C$, l’activation $g=C/K_R$ et le signal d’adaptation $a=C/K_{adapt}$. Les deux échelles sont identiques dans la référence. Dans la variante, $r$ représente une sensibilité effective de la voie de signalisation. La variante est une hypothèse phénoménologique, sans mesure directe des constantes de liaison.

$$
\dot r = \frac{10 k_1 + 0.05 k_2 a}{1+10a}(1-r)
          - \frac{k_1 + k_2 a}{1+a}r,
\qquad Y=\frac{rg}{1+g}.
$$

| Paramètre | Référence | Variante |
| --- | ---: | ---: |
| Échelle d’activation $K_R$ | 100 nM | 100 nM |
| Échelle d’adaptation $K_{adapt}$ | 100 nM | 10 nM |
| $k_1$ | 0,036 min⁻¹ | 0,024 min⁻¹ |
| $k_2$ | 0,666 min⁻¹ | 0,666 min⁻¹ |

Les deux essais emploient $\sigma=0{,}2365$ min⁻¹, valeur exploratoire des cellules hors foyer du scénario confluent. Les pertes internes, l’export, la dégradation externe et le rapport de volumes restent ceux du calcul 2D. Le lancement 2D garde par défaut $k_2=18{,}5 k_1$, y compris si on change `--k1`. La variante fixe explicitement $k_2$ pour préserver la désensibilisation à forte dose.

## Perfusion et récupération après lavage

La perfusion impose la concentration externe et évacue le cAMP sécrété. La cellule commence à l’équilibre à 0 nM externe, avec une synthèse basale non nulle. Le fichier `*_perfusion.csv` compare une impulsion de 1 min à 10 nM et une exposition maintenue 5 min à 10 nM. Le flux net exporté est $k_t$ fois l’excès de concentration intracellulaire par rapport au repos. La variante atteint son pic à 0,71 min et la référence à 1,24 min.

Pour mesurer la récupération, on applique deux stimulations de 5 min à la même concentration. La durée du lavage à 0 nM va de 0 à 20 min par pas de 0,1 min, **de la fin de la première stimulation au début de la deuxième**. On intègre le flux sur chaque fenêtre de stimulation. Pour la seconde, on soustrait la sécrétion résiduelle d’un témoin qui n’a reçu que la première. Le CSV `*_lavage.csv` donne le rapport des quantités $Q_2/Q_1$. À lavage nul, la stimulation est continue. Ce point renseigne sur la sécrétion persistante.

[Dinauer, Steck et Devreotes (1980), fig. 4 et 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC2111500/) rapportent une demi-récupération en **3 à 4 min**, avec une réponse déjà détectable après 30 s de lavage à la suite d’une stimulation à 10 nM. Ils normalisent leurs courbes par le plateau de récupération. Le modèle rapporte la seconde sécrétion nette à la première et tend vers 100 %. La comparaison porte sur l’ordre de grandeur des temps.

Pour explorer les paramètres, j’ai retenu comme repères à 10 nM une sécrétion résiduelle proche de 10 % du pic à 5 min et un délai de récupération à 50 % proche de 3,5 min. Le premier chiffre traduit en critère numérique la forte atténuation décrite dans l’article. **10 % est un choix de modélisation.** La comparaison suivante isole les deux ajustements à $k_2$ constant.

| Réglage à 10 nM | Flux net à 5 min / pic | Réponse après 30 s de lavage | Lavage pour atteindre 50 % |
| --- | ---: | ---: | ---: |
| Référence | 76,6 % | 79,8 % | Déjà au-dessus sans lavage |
| Baisse de $k_1$ seule | 73,8 % | 73,8 % | Déjà au-dessus sans lavage |
| Baisse de $K_{adapt}$ seule | 10,7 % | 17,7 % | 2,22 min |
| Deux changements | 9,9 % | 12,7 % | 3,48 min |

Avec la variante, les délais de demi-récupération à 100 nM, 1 µM et 10 µM valent respectivement 3,75, 3,15 et 3,04 min. À 10 nM, il faut 10,06 min pour retrouver 90 % de la réponse. Il existe donc une réfractarité relative, sans verrou temporel. Les ajustements sont provisoires. [Gregor et coll. (2010), fig. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3120019/) observent aussi des réponses successives sous stimulation continue et des fluctuations à faible concentration. Cette cinétique déterministe à signal fixé ne reproduit pas ces comportements. Les amplitudes et la sensibilité aux très faibles concentrations restent à confronter aux expériences.

## Quand la sécrétion reste dans le milieu

On simule une cellule et un volume externe bien mélangé égal à cinq volumes cellulaires. Cette approximation correspond à la limite homogène d’un tapis confluent. Pendant 60 min, le système rejoint son repos. On ajoute alors du cAMP **uniquement à l’extérieur**. L’équation $\dot g=k_t b/h-k_e g$ laisse la sécrétion et la dégradation agir librement. Le témoin sans relais conserve seulement le flux basal, d’où $C(t)=C_{repos}+\Delta C\exp(-k_e t)$.

| Mesure | Référence | Variante |
| --- | ---: | ---: |
| Repos externe | 0,785 nM | 0,634 nM |
| Premier ajout testé provoquant une hausse interne de 1 µM | +2,1 nM | +13,5 nM |
| Pic externe après +20 nM | 566,5 nM | 132,4 nM |
| Pic interne après +20 nM | 12,01 µM | 2,82 µM |
| Seconde réponse à +20 nM après 10 min | 75,0 % | 6,1 % |
| Après 15 min | 96,6 % | 48,0 % |
| Après 20 min | 99,5 % | 83,5 % |

- `*_doses.csv` mesure la hausse maximale du cAMP interne pendant 10 min après un ajout de 0 à 30 nM par pas de 0,1 nM. Le repère de 1 µM sert à comparer deux courbes de formes différentes. Il ne commande aucune activation dans le code.
- `*_milieu.csv` suit l’ajout de +20 nM pendant 35 min, avec la décroissance passive pour témoin. Cette dose donne une réponse amplifiée pour les deux réglages. Le système revient au voisinage du repos sans nouvelle impulsion spontanée.
- `*_double_ajout.csv` compare deux ajouts instantanés de +20 nM, séparés de 3 à 25 min. On mesure le supplément exporté sur 10 min après chaque ajout en soustrayant, pour le second, la trajectoire à ajout unique. L’intervalle est mesuré **entre les deux ajouts**, sans lavage. La présence prolongée du premier signal modifie la récupération.

**Un rapport de 48 % à 15 min ne prédit aucune période collective.** Cette expérience mesure l’aptitude à répondre à une seconde sollicitation donnée. L’étape suivante devra établir si une petite source peut exciter des voisines malgré la diffusion et si des fronts se répètent sans stimulation imposée.

## Contrôles numériques

Le pas courant est 0,01 min, soit 0,6 s. En le divisant par deux, le pic externe de la variante après +20 nM passe de 132,427 à 132,413 nM et le rapport à 15 min de 47,956 à 47,945 %. Le délai de demi-récupération après lavage à 10 nM varie de moins de 0,001 min. Les [tests automatisés](../test_simulation.py) vérifient entre autres la solution analytique pendant le lavage, la décroissance sans export, l’équivalence avec un tapis uniforme et la convergence des réponses en milieu fermé.
