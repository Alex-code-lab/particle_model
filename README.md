# Vagues de cAMP chez *Dictyostelium*

Le [modèle principal 2D](simuler_vagues_camp_2d.py) simule des cellules en début de famine. Des cellules pionnières émettent des impulsions de cAMP. Les cellules relais répondent au signal local, qui diffuse et se dégrade sous l’action de la PDE.

L’objectif est de comparer la période et l’amplitude des oscillations locales ainsi que la propagation des fronts aux observations expérimentales avant l’agrégation. Les paramètres actuels restent à calibrer.

## Lancer le modèle 2D

Depuis la racine du dépôt, avec l’environnement Conda du projet installé localement, exécuter

```bash
conda activate particle_model
python simuler_vagues_camp_2d.py
```

Le script utilise NumPy, SciPy, PyTorch, pandas et Matplotlib. Les paramètres se trouvent en tête du fichier. Par défaut, la simulation couvre 600 minutes sur un carré de 1 000 µm de côté avec des mailles de 2 µm. Les concentrations de cAMP sont enregistrées en mol/L et affichées en nM dans le notebook.

Chaque lancement crée un dossier daté dans `../simulations/`, à côté du dépôt. Les sorties occupent plusieurs Go pour la durée par défaut.

| Fichier | Contenu |
| --- | --- |
| `simulation_parameters.txt` | Paramètres et effectifs demandés et placés |
| `field_diagnostics.csv` | Activité des pionnières et des relais, récepteurs, production et dégradation |
| `fields/*.npy` et `field_times.csv` | Grilles de cAMP et de PDE et instants correspondants |
| `simulation_data.csv` | Positions et états internes des cellules |
| `frame_*.png` | Vues des cellules et des deux champs |

## Analyser une simulation

Ouvrir [analyse/vagues_camp.ipynb](analyse/vagues_camp.ipynb) dans Jupyter depuis le dépôt ou le dossier `analyse/`. Choisir le dossier avec `RUN_NAME` dans la première cellule de code et exécuter les cellules dans l’ordre. Le notebook lit la résolution et le seuil d’activation dans les paramètres de la simulation choisie.

Pour repérer une onde, suivre le déplacement du front sur les cartes et le kymographe, puis comparer les décalages entre régions. La superposition des cellules au champ de cAMP aide à délimiter la période précédant la formation des amas.

### Référence locale du 7 juin 2026

Le notebook pointe par défaut vers `simu_2026-06-07_09-04-32`, la dernière simulation complète retrouvée lors du tri. Le dossier plus récent `simu_2026-07-02_08-13-32` était vide. Les données de simulation sont extérieures au dépôt.

| Paramètre | Simulation du 7 juin | Modèle 2D actuel |
| --- | ---: | ---: |
| Diffusion du cAMP `D_CAMP` (µm²/min) | 400 | 5 000 |
| Dégradation par la PDE `k_PDE` | 80 000 | 20 000 |

La simulation du 7 juin comptait **4 614 cellules, dont 9 pionnières**, pour 8 000 demandées. Le placement aléatoire impose une distance minimale entre cellules et limite le nombre d’essais. Pour comparer les densités, utiliser `N_CELLS_PLACED` dans les nouvelles sorties ou compter les identifiants au premier instant dans les anciennes.

Le modèle actuel divise la diffusion en plusieurs sous-pas et a retiré l’inhibition directe de la sécrétion par la PDE. La PDE intervient toujours dans la dégradation et le réarmement. Reprendre uniquement les deux valeurs du tableau ne suffit donc pas à reproduire la simulation de juin.

## Isoler les mécanismes

- [Oscillations 0D](modeles_reduits/oscillations_0d.ipynb) étudie séparément une pionnière autonome et la réponse d’une cellule relais à des impulsions imposées.
- [Propagation 1D](modeles_reduits/propagation_1d.py) suit la transmission le long de 40 compartiments. Lancer `python modeles_reduits/propagation_1d.py`.

Ces essais ont leurs propres équations et paramètres. Le commit `9648a45` conserve les anciennes variantes et le modèle principal sous son ancien nom `complet.py`.
