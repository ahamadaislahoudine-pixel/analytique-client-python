# Analytique client en Python : churn, panier d'achat, segmentation, anomalies

Quatre cas classiques de l'analytique client, chacun dans un notebook Python commenté :

| Notebook | Question métier | Méthode |
|---|---|---|
| `01_churn_telecom` | Quels clients télécom vont résilier, et pourquoi ? | arbre de décision CART, comparaison de modèles, validation croisée groupée |
| `02_panier_apriori` | Quels produits sont achetés ensemble ? | règles d'association, Apriori programmé avec pandas |
| `03_segmentation_vehicules` | Quels segments de véhicules se dégagent ? | K-means, CAH, mélange gaussien, silhouette, ACP |
| `04_anomalies_consommation` | Quels clients ont une consommation anormale ? | Isolation Forest et densité par mélange gaussien |

Travail réalisé dans le cadre du cours *Data Science* (M2, Université Côte d'Azur, 2026-2027). Les travaux pratiques ont d'abord été faits dans IBM SPSS Modeler (Watson Studio), avec des flux visuels. Je les ai refaits ici en Python, de bout en bout, en ajoutant les contrôles qui manquaient.

## 1. Churn télécom

2 070 clients d'un opérateur, dont 39 % ont résilié.

**Le point clé : une base pleine de doublons.** Elle ne contient que 621 profils distincts, recopiés jusqu'à 12 fois sous des identifiants différents. Avec un découpage aléatoire, les copies d'un même client se retrouvent dans l'apprentissage et dans le test, et le score est surestimé. Toute l'évaluation est donc faite **par profil** (`GroupShuffleSplit`, `StratifiedGroupKFold`).

| Modèle | AUC, CV groupée | AUC, test | Exactitude, test | AUC, CV aléatoire (biaisée) |
|---|---|---|---|---|
| Forêt aléatoire | **0,859** | **0,900** | **0,877** | 0,925 |
| Gradient boosting | 0,828 | 0,843 | 0,861 | 0,921 |
| Arbre CART | 0,771 | 0,856 | 0,809 | 0,845 |
| Régression logistique | 0,727 | 0,770 | 0,700 | 0,764 |

![Importance des variables](figures/churn_importance.png)

- La situation familiale, le sexe, le nombre d'enfants et le revenu sont les variables les plus utiles. Les célibataires partent deux fois plus que les clients mariés (57 % contre 27 %).
- Les scores de churn sont calculés hors échantillon pour tous les clients : 8 clients encore abonnés ont une probabilité de départ d'au moins 85 % (`outputs/clients_a_risque.csv`).
- Le modèle final est appliqué à un fichier de clients sans étiquette, comme en production (`outputs/scores_customers_to_predict.csv`).

## 2. Panier d'achat

786 tickets de caisse, 10 produits.

![Produits achetés ensemble](figures/panier_coachats.png)

- L'algorithme Apriori est programmé directement (ensembles fréquents par niveaux, élagage, génération des règles), avec les indicateurs support, confiance, lift et deployability. Une règle est recalculée à la main pour vérification.
- Avec un support d'antécédent d'au moins 9 % et une confiance d'au moins 80 %, on obtient 4 règles. Par exemple : **surgelés + lait → boulangerie**, avec une confiance de 83,5 % et un lift de 1,95.
- Les paires les plus fréquentes ne sont pas les plus liées : leur lift reste proche de 1, car elles sont fréquentes surtout parce que chaque produit l'est. Les lifts les plus forts (légumes frais + viande) concernent trop peu de tickets pour être utiles.
- Chaque client reçoit au plus une recommandation : le conséquent de la meilleure règle applicable, s'il n'est pas déjà dans son panier.

## 3. Segmentation de véhicules

152 modèles décrits par 10 caractéristiques (prix, moteur, dimensions, consommation).

![Segments](figures/segmentation_acp.png)

K-means, CAH (Ward) et mélange gaussien sont comparés pour 2 à 7 groupes avec le coefficient de silhouette. K-means avec 4 groupes donne quatre segments interprétables :

| Segment | Modèles | Part des ventes | Exemples |
|---|---|---|---|
| Compactes et berlines économiques | 65 | 41 % | Toyota Camry, Honda Civic |
| Grandes berlines, premium et sportives | 52 | 23 % | Ford Taurus, Ford Mustang |
| SUV et monospaces | 25 | 23 % | Ford Explorer, Dodge Caravan |
| Gros utilitaires | 10 | 14 % | Ford F-Series, Dodge Ram |

## 4. Anomalies de consommation

10 000 clients mobiles, consommation de la veille en voix et en données (en échelle logarithmique, ln(1 + x)).

![Anomalies](figures/anomalies_nuage.png)

- Deux méthodes de principe très différent signalent chacune 1 % des clients. Elles ont 80 % d'alertes en commun, et leurs scores ont une corrélation de rang de 0,93.
- La plupart des alertes concernent des clients dont un des deux usages est quasi nul. Quelques-unes sont des consommations extrêmes, à examiner en priorité pour la fraude.
- Les 503 lignes avec une valeur manquante sont traitées à part plutôt que remplacées par des valeurs inventées.

## Lancer les notebooks

Les notebooks sont déjà exécutés : les résultats sont visibles directement sur GitHub. Pour les relancer :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Puis ouvrir les notebooks dans VS Code ou Jupyter et choisir le noyau `.venv`.

## Structure

```
.
├── data/        # données des travaux pratiques
├── notebooks/   # 01 churn, 02 panier, 03 segmentation, 04 anomalies
├── figures/     # graphiques générés
├── outputs/     # fichiers produits : clients à risque, scores, recommandations, alertes
└── requirements.txt
```
