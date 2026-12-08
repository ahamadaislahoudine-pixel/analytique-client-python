# Analytique client en Python : churn, panier d'achat, segmentation, anomalies

Quatre cas classiques de l'analytique client, chacun dans un notebook Python commenté :

| Notebook | Question métier | Méthode |
|---|---|---|
| `01_churn_telecom` | Quels clients télécom vont résilier, et pourquoi ? | validation croisée groupée contre la fuite de données, comparaison de modèles, coût des erreurs, segmentation |
| `02_panier_apriori` | Quels produits sont achetés ensemble ? | règles d'association, Apriori programmé avec pandas |
| `03_segmentation_vehicules` | Quels segments de véhicules se dégagent ? | K-means, CAH, mélange gaussien, silhouette, ACP |
| `04_anomalies_consommation` | Quels clients ont une consommation anormale ? | Isolation Forest et densité par mélange gaussien |

Travail réalisé dans le cadre du cours *Data Science* (M2, Université Côte d'Azur, 2026-2027). Les travaux pratiques ont d'abord été faits dans IBM SPSS Modeler (Watson Studio), avec des flux visuels. Je les ai refaits ici en Python, de bout en bout, en ajoutant les contrôles qui manquaient.

## 1. Churn télécom

2 070 clients d'un opérateur, dont 39 % ont résilié.

### Le point clé : éviter la fuite de données due aux doublons

**Le constat.** La base ne contient que 621 profils distincts. Les autres lignes sont des copies d'un même client, recopié jusqu'à 12 fois sous des identifiants différents (même âge et même revenu au centime près, parfois avec un forfait différent).

**Le risque.** Avec une validation croisée classique, les lignes sont réparties au hasard entre apprentissage et validation. Les copies d'un même client se retrouvent donc des deux côtés. Le modèle est alors évalué sur des clients qu'il a déjà vus pendant l'apprentissage : il lui suffit de les reconnaître, sans avoir appris de règle générale. Le score obtenu est trop optimiste, et il ne correspond pas à ce qui se passera avec de vrais nouveaux clients. C'est une **fuite de données** : une information de la validation est présente dans l'apprentissage.

**La solution.** On attribue à chaque ligne l'identifiant de son profil, puis on découpe **par groupe** :
- `GroupShuffleSplit` pour mettre 20 % des profils de côté comme test final ;
- `StratifiedGroupKFold` pour la validation croisée à 5 plis, qui garde aussi la même proportion de churners dans chaque pli.

Toutes les copies d'un client restent ainsi du même côté. Le code vérifie qu'aucun profil n'est commun à l'apprentissage et au test.

**L'effet mesuré.** Les mêmes modèles, évalués de trois façons :

![Effet des doublons sur le score](figures/churn_doublons.png)

La validation aléatoire surestime l'AUC de 0,02 à 0,09 selon le modèle. L'écart est le plus fort pour les modèles à base d'arbres, qui mémorisent facilement des lignes identiques. Les scores de la validation groupée sont proches de ceux obtenus sur une base dédoublonnée (sauf pour l'arbre seul, plus instable) : ce sont eux qu'il faut annoncer.

### Comparaison des modèles

| Modèle | AUC, CV groupée | AUC, test | Exactitude, test | AUC, CV aléatoire (biaisée) |
|---|---|---|---|---|
| Forêt aléatoire | **0,859** | **0,900** | **0,877** | 0,925 |
| Gradient boosting | 0,828 | 0,843 | 0,861 | 0,921 |
| Arbre CART | 0,771 | 0,856 | 0,809 | 0,845 |
| Régression logistique | 0,727 | 0,770 | 0,700 | 0,764 |

![Courbes ROC et précision-rappel](figures/churn_roc_pr.png)

La courbe précision-rappel est la plus parlante pour une campagne de fidélisation : avec la forêt aléatoire, on peut repérer 75 % des churners tout en gardant environ 85 % de vrais churners parmi les clients contactés. Le hasard donnerait 34 %.

![Matrices de confusion](figures/churn_matrices_confusion.png)

Au seuil de 0,5, la forêt aléatoire ne signale à tort que 17 clients fidèles, et rate 35 churners sur 142.

### Importance des variables

![Importance des variables](figures/churn_importance.png)

- La situation familiale, le sexe, le nombre d'enfants et le revenu sont les variables les plus utiles. Les célibataires partent deux fois plus que les clients mariés (57 % contre 27 %).
- L'importance est mesurée par permutation sur le test : de combien l'AUC baisse quand on mélange une variable.

### Coût des erreurs et choix du seuil

Un faux positif coûte une offre de fidélisation inutile, un faux négatif coûte un client perdu. Avec des montants hypothétiques (offre à 80 €, client perdu à 250 €), on cherche le seuil qui minimise le coût total.

![Coût selon le seuil](figures/churn_cout_seuil.png)

| Stratégie | Coût moyen par client |
|---|---|
| Ne contacter personne | 97 € |
| Contacter tout le monde | 80 € |
| Modèle, seuil 0,5 | 55 € |
| Modèle, **seuil optimal 0,36** | **51 €** |

Comme un client perdu coûte plus cher qu'une offre, le meilleur seuil est en dessous de 0,5. La théorie donne 80 / 250 = 0,32, très proche du seuil trouvé. Les montants se changent en une ligne pour s'adapter aux vrais coûts de l'entreprise.

### Segmentation des clients

![Segmentation des clients](figures/churn_segmentation_acp.png)

Les 621 profils distincts sont regroupés par K-means (nombre de groupes choisi par la silhouette), puis projetés sur les deux premiers axes d'une ACP.

| Segment | Clients | Churn | Profil |
|---|---|---|---|
| 2 | 304 | **18 %** | revenus élevés, plus âgés, faible consommation |
| 1 | 222 | 39 % | surtout des femmes, revenus modestes, gros consommateurs |
| 3 | 95 | **58 %** | surtout des hommes, appels internationaux, peu de prélèvement automatique |

Les segments sont peu séparés (silhouette de 0,17), mais leurs taux de churn vont de 18 % à 58 % : le segment 3 est la cible prioritaire.

### Résultats exploitables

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
