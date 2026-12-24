# Paceptron : cahier des charges

24 déc. 2026 · @Corentin

## Vision et consignes

Paceptron (pace + perceptron) est une application web qui, à partir d’un parcours GPX et d’un profil de cycliste, calcule la répartition d’effort la plus efficace et la montre sur une carte. C’est un projet de portfolio (software engineering et ML), porté par un développeur novice en cyclisme et sans capteur de puissance.

**Périmètre**

- Cœur du projet : milestones M0 à M4.
- Bonus : M5 (deep learning). Finition : M6.
- Extension facultative : comparer l’optimiseur à un agent de reinforcement learning (Gymnasium, Stable-Baselines3).

**Consignes pour Claude Code**

1. Avancer un milestone à la fois et ne passer au suivant qu’une fois ses critères de validation remplis.
2. Écrire les tests avec le code, d’abord sur des cas physiques calculables à la main.
3. Expliquer les notions de cyclisme (CdA, puissance critique, W′) dans le README et le code.
4. Ne jamais présenter une valeur estimée comme mesurée.
5. Demander avant d’ajouter un service payant ou une dépendance à une plateforme externe.
6. Converser avec le porteur du projet en français.
7. Écrire toute la codebase en anglais : noms, commentaires, tests, messages de commit, README et documentation du dépôt.
8. Livrer l’application entièrement en anglais : interface, messages d’erreur, exports PDF. Ce cahier des charges reste en français.

## Parcours utilisateur et UX

Un visiteur doit obtenir un premier résultat en un clic, sans compte ni capteur.

### 1. Accueil

Carte 3D animée d’un col avec deux cyclistes virtuels. Deux actions : « Try a sample rider » et « Create my profile ».

### 2. Profil du coureur

- Essentiel : poids, taille, niveau (débutant, amateur, expert), type et poids du vélo.
- Position : mains en haut, en bas du guidon, ou contre-la-montre (sert à estimer le CdA).
- Avancé et facultatif : puissance critique, W′, fréquence cardiaque maximale, import de fichiers FIT.
- Si la puissance est inconnue, elle est estimée d’après le niveau et affichée comme « estimated ».

### 3. Parcours et conditions

- Bibliothèque de parcours ou import GPX.
- Affichage : distance, dénivelé, profil d’altitude, montées détectées.
- Date et heure de départ, avec météo automatique si les prévisions existent, sinon réglage manuel du vent et de la température.
- Objectif : « As fast as possible » ou « Finish comfortably ».

### 4. Calcul

Progression avec les vraies étapes (nettoyage de l’altitude, segmentation, vent, optimisation), puis affichage automatique du résultat.

### 5. Résultats

- Temps prévu avec marge d’incertitude, vitesse moyenne, gain face à un effort constant.
- Carte colorée selon la puissance conseillée.
- Graphique altitude, puissance et W′ restant, synchronisé avec la carte.
- Course contre un « fantôme » à puissance constante.
- Feuille de route en watts et en effort ressenti (« easy », « steady », « hard »).

### 6. Ajuster et exporter

Modifier une hypothèse (vent, poids, départ prudent), comparer deux scénarios côte à côte, exporter en PDF ou en fichier de parcours, partager un lien.

### Cas d’erreur à gérer

- GPX illisible : message clair indiquant quoi corriger.
- Altitude absente : complétée par un modèle de terrain.
- Parcours trop dur pour le profil : avertissement, pas de stratégie irréaliste.
- Données estimées : incertitude plus large, et mention que le conseil n’est ni médical ni validé sur route.

## Fonctionnalités et modèle de calcul

| Fonctionnalité | Contenu | Milestone |
| --- | --- | --- |
| Ingestion | GPX, FIT et TCX, lissage de l’altitude, segments avec pente et cap | M1 |
| Simulation | Puissance vers vitesse, avec vent et météo | M2 |
| Application web | Profil, choix ou import du parcours, carte, graphiques | M3 |
| Stratégie | Optimisation de la puissance sous contrainte physiologique | M4 |
| Scénarios | Comparaison, export PDF et fichier, lien de partage | M4, M6 |
| Personnalisation | Dérive cardiaque et fatigue prédites | M5 |
| Démo | Course fantôme 3D, profils fictifs, parcours préchargés | M6 |

### Physique

Puissance au pédalier (modèle de Martin et al., forme simplifiée proposée). v est la vitesse au sol, v\_air la vitesse relative à l’air, θ l’angle de pente, η le rendement de la transmission :

```latex
P = \frac{v}{\eta}\left(\tfrac{1}{2}\rho\,C_dA\,v_{air}|v_{air}| + mg\,(C_{rr}\cos\theta + \sin\theta) + ma\right)
```

### Fatigue

W′ est l’énergie disponible au-dessus de la puissance critique (CP). Au-dessus de CP, elle se vide à raison de P − CP. En dessous, proposition de récupération différentielle :

```latex
\frac{dW'_{bal}}{dt} = (CP - P)\,\frac{W'_0 - W'_{bal}}{W'_0}
```

### Optimisation

Minimiser le temps total, avec W′ restant toujours positif et une puissance bornée. Outils prévus : CasADi et IPOPT. La référence de comparaison est une puissance constante soumise aux mêmes contraintes.

## Architecture et technologies

Le moteur de calcul est une bibliothèque Python indépendante de l’interface et de toute plateforme externe.

| Couche | Technologies |
| --- | --- |
| Moteur | Python, NumPy, pandas, SciPy, gpxpy, fitdecode, CasADi, IPOPT |
| API | FastAPI en fonction Python sur Vercel, sans worker permanent |
| Interface | React, TypeScript, MapLibre GL, deck.gl, Apache ECharts |
| Machine learning | PyTorch, MLflow, ONNX |
| Qualité et déploiement | uv (workspace), pytest, pytest-cov, Ruff, mypy (strict), Playwright, Docker, GitHub Actions |

**Hébergement : Vercel.** Sur l’offre gratuite (usage personnel non commercial), une fonction dure au plus 300 s, et un paquet Python est limité à 500 Mo ([limites Vercel](https://vercel.com/docs/functions/limitations)). RQ, prévu au départ, est retiré car il demande un processus permanent. Dès M3, vérifier que CasADi et IPOPT se déploient. Pour M5, inférer avec ONNX Runtime sans embarquer PyTorch.

**Docker** ne sert pas à l’hébergement : c’est une image de test reproductible (installe le moteur et lance les tests), construite en CI.

**Organisation** : workspace uv, chaque dossier Python (`core/`, puis `api/`, `ml/`) est un paquet avec ses propres dépendances, pour que le déploiement Vercel n’embarque ni PyTorch ni le code ML. Les dossiers sont créés au milestone qui en a besoin.

**Licence** : aucune. Le code est public pour le portfolio, tous droits réservés.

Arborescence proposée :

```
core/        moteur : ingestion, physique, fatigue, optimisation
api/         FastAPI et tâches de calcul
web/         application React
ml/          préparation des données, entraînement, évaluation
data/        scripts de téléchargement (aucune donnée personnelle versionnée)
tests/       unitaires, intégration, bout en bout
```

Toutes les sources alimentent un même format interne « profil du coureur » (poids, CP, W′, historique) :

1. Saisie manuelle ou profil fictif.
2. Import de fichiers FIT ou GPX fournis par le coureur.
3. Plus tard, connecteurs externes (Intervals.icu, Garmin), après vérification de leurs conditions.

## Milestones et validation

L’ordre est M0 à M6, avec une première version en ligne dès M3. Les seuils chiffrés sont des propositions à ajuster après les premières mesures.

### M0. Socle

Dépôt, outillage, intégration continue : workspace uv, Ruff, mypy strict, pytest avec mesure de couverture (sans seuil), image Docker de test, GitHub Actions. Travail par branches et pull requests vers `main`.

- [ ] Lint et tests passent en CI
- [ ] L’image Docker se construit

### M1. Ingestion

Lire GPX, FIT et TCX (format des collections de Fister), lisser l’altitude, segmenter.

- [ ] Distance à moins de 1 % d’une référence
- [ ] Dénivelé à moins de 10 % d’une référence
- [ ] Fichiers corrompus ou incomplets rejetés avec un message clair

### M2. Moteur physique

Puissance vers vitesse, météo, estimation du CdA (méthode de Chung).

**Préalable, à faire dès M1 :** un script d’audit compte, par cycliste, les sorties à vélo contenant à la fois GPS, altitude et puissance (au moins 90 % des points). Seuil proposé pour continuer : au moins 30 sorties extérieures pour un même cycliste, dont 20 pour le calibrage et 10 pour le test. Sinon, s’arrêter et chercher une autre source.

- [ ] Tests analytiques : plat sans vent, forte montée, vent de face contre vent arrière
- [ ] Erreur de temps mesurée sur des sorties non utilisées pour le calibrage (cible : médiane sous 5 %)

### M3. Première version en ligne

Import GPX, puissance choisie, simulation sur la carte.

- [ ] Un exemple testable en un clic sur l’URL publique
- [ ] Test de bout en bout avec Playwright

### M4. Fatigue et optimisation

W′bal, optimisation, comparaison de scénarios.

- [ ] W′ ne devient jamais négatif
- [ ] Le temps optimisé n’est jamais pire que la puissance constante, à contraintes égales
- [ ] Sur terrain plat sans vent, la stratégie est quasi constante

### M5. Personnalisation par deep learning

Prédire la fréquence cardiaque et sa dérive (TCN, puis Transformer).

- [ ] Baseline simple établie avant tout réseau de neurones
- [ ] Le modèle la bat sur des cyclistes jamais vus
- [ ] Résultats reproductibles et suivis dans MLflow

### M6. Finition portfolio

- [ ] Course fantôme 3D
- [ ] README avec schéma d’architecture, résultats et limites
- [ ] Vidéo de démonstration

## Données et protocole de validation

Le développement ne dépend d’aucune donnée personnelle du porteur du projet.

| Source | Contenu | Usage | Point à vérifier |
| --- | --- | --- | --- |
| [Collections de Fister et al.](https://www.researchgate.net/publication/320851785_A_collection_of_sport_activity_datasets_with_an_emphasis_on_powermeter_data) | Activités TCX anonymisées d’un petit groupe de cyclistes, volume avec puissance non publié | Parsing (M1), physique (M2) | Présence du GPS et de la puissance. Recherche seulement, tracés à ne pas publier |
| [GoldenCheetah OpenData](https://osf.io/6hfpz/) | Puissance, FC, cadence, distance, altitude, sans GPS | Fatigue et deep learning (M4, M5) | Filtrer le vélo, retirer les valeurs aberrantes |
| [Courses géolocalisées](https://www.researchgate.net/publication/384929754_Geospatial_Road_Cycling_Race_Results_Data_Set) | Tracés GPX et résultats de courses | Parcours de démonstration | Licence |
| [Open-Meteo](https://open-meteo.com/en/terms) | Météo passée et prévisions | Vent, température | Usage non commercial, attribution |
| IGN ou Copernicus | Altitude | Corriger le profil | Accès et licence |
| Données synthétiques | Sorties générées par le moteur | Tests unitaires | Ne valident pas la physique |

### Protocole

- Physique : estimer CdA et roulement (et la masse si inconnue) sur une partie des sorties, mesurer l’erreur sur les autres, les plus récentes de préférence. Masse et coefficients sont difficiles à séparer : signaler cette incertitude.
- Deep learning : séparer entraînement, validation et test par cycliste, pour éviter les fuites.
- Démo : profils fictifs débutant, amateur et expert sur des parcours connus.
- Publier les métriques d’erreur et la comparaison aux baselines dans le README.

## Contraintes et limites

- **Strava** : aucune donnée de son API dans l’IA, ni en entraînement ni en fonctionnement ([politique API](https://www.strava.com/legal/api_policy), rapportée par des [sources tierces](https://aifitnessapi.com/integrate/strava-api)). Pas d’intégration dans ce projet sans confirmation de Strava.
- **Vie privée** : couper le début et la fin des traces publiées pour masquer les domiciles. Demander un accord écrit pour les fichiers donnés par des proches.
- **Licences** : vérifier chaque jeu de données avant de le redistribuer. Le dépôt contient des scripts de téléchargement, pas les données.
- **Honnêteté** : les stratégies conseillées n’ont pas été testées sur route, et le README doit le dire.

### Questions ouvertes

- [ ] Fister suffit-il pour valider M2 ? Non vérifié : lancer l’audit décrit en M2 avant de s’y fier.
- [x] Hébergement de la démo publique : Vercel (décidé).
- [ ] Poste visé (ML, AI engineering, software) : pas encore fixé. M5 reste un bonus, à décider après M4.
