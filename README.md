# Classification de livres arabes — Étudiant 3 (Word2Vec)

**Mini-projet NLP — Master 2 HPC, USTHB 2026/2027**

Cette partie du mini-projet porte sur la classification thématique de livres arabes collectés depuis Safahat.org. Elle utilise Word2Vec pour transformer les livres en représentations vectorielles, puis compare les performances de cinq classifieurs selon deux architectures d'apprentissage des embeddings : **Skip-gram et CBOW**.

Le projet comprend les étapes suivantes :

1. Collecte des livres (*Web Scraping*).
2. Prétraitement des textes arabes (*Preprocessing*).
3. Vectorisation avec Word2Vec (*Skip-gram et CBOW*).
4. Entraînement et évaluation des cinq classifieurs.
5. Comparaison expérimentale des deux architectures Word2Vec.

## 1. Objectifs du projet

- Collecter au minimum 25 livres du thème **Politique** (`politique`).
- Collecter au minimum 25 livres du thème **Critique littéraire** (`critique_litteraire`).
- Nettoyer et prétraiter les textes arabes.
- Apprendre des représentations vectorielles avec Word2Vec.
- Étudier deux architectures :
  - Skip-gram (`sg=1`).
  - CBOW (`sg=0`).
- Transformer chaque livre en un vecteur de taille fixe.
- Entraîner et comparer cinq classifieurs : SVM, Decision Tree, Random Forest, KNN et Logistic Regression.
- Comparer les performances de Skip-gram et CBOW avec les mêmes données, les mêmes paramètres et le même protocole d'évaluation.

## 2. Installation

Depuis la racine du dépôt :

Créer un environnement virtuel :

```bash
python -m venv .venv
```

Windows :

```bash
.venv\Scripts\activate
```

Linux / macOS :

```bash
source .venv/bin/activate
```

Mettre à jour pip et installer les dépendances :

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Exécution du pipeline

Les commandes doivent être exécutées depuis la racine du projet.

### Étape 1 — Collecter les livres (Scraping)

```bash
python -m src.scraping.scraper_safahat --limit 25
```

Le script utilise les catégories Safahat suivantes :

- Politique : https://www.safahat.org/books/categories/politics/
- Critique littéraire : https://www.safahat.org/books/categories/literary.criticism/

Le script :

- Collecte les chapitres des livres.
- Attend entre les requêtes.
- Vérifie `robots.txt`.
- Reprend les livres déjà récupérés.
- Évite les URLs dupliquées.

Les fichiers générés sont :

```text
data/raw/student_3_books.jsonl
data/metadata/student_3_books.csv
```

Le nombre de livres effectivement récupérés dépend de leur accessibilité sur le site. Le script ne garantit pas que tous les livres demandés seront accessibles.

### Étape 2 — Prétraiter les textes arabes (Preprocessing)

```bash
python -m src.preprocessing.preprocess_arabic
```

Le prétraitement comprend les opérations suivantes :

1. Suppression des signes diacritiques et du tatweel.
2. Normalisation de certaines variantes de lettres arabes.
3. Tokenization : conservation des séquences de lettres arabes.
4. Suppression des stopwords.
5. Suppression des tokens d'une seule lettre.
6. Étiquetage des documents trop courts (`too_short`).
7. Découpage stratifié par thème : environ 2/3 pour le train et 1/3 pour le test, avec `SEED=42`.

Le fichier généré est :

```text
data/processed/student_3_preprocessed.jsonl
```

Ce fichier contient notamment les identifiants, les thèmes, les tokens prétraités et les informations relatives au découpage train/test.

### Étape 3 — Vectoriser avec Word2Vec

```bash
python -m src.vectorization.vectorize_word2vec
```

Le script entraîne les deux architectures Word2Vec avec les mêmes paramètres :

| Paramètre | Skip-gram | CBOW |
|---|---:|---:|
| `sg` | 1 | 0 |
| `vector_size` | 100 | 100 |
| `window` | 5 | 5 |
| `min_count` | 1 | 1 |
| `epochs` | 30 | 30 |
| `seed` | 42 | 42 |
| `workers` | 1 | 1 |

Deux architectures sont disponibles :

**A. Skip-gram (`sg=1`)**

Skip-gram utilise le mot central pour prédire les mots qui apparaissent dans son contexte.

Dossier de sortie :

```text
data/processed/word2vec/
```

**B. CBOW (`sg=0`)**

CBOW utilise les mots du contexte pour prédire le mot central.

Dossier de sortie :

```text
data/processed/word2vec_cbow/
```

Le script permet également d'exécuter une seule architecture :

Skip-gram uniquement :

```bash
python -m src.vectorization.vectorize_word2vec --arch skipgram
```

CBOW uniquement :

```bash
python -m src.vectorization.vectorize_word2vec --arch cbow
```

Les deux architectures sont exécutées par défaut.

**Comment un livre devient-il un vecteur ?**

Pour chaque architecture :

1. Word2Vec apprend un vecteur de 100 dimensions pour chaque mot observé dans les livres du train.
2. Pour représenter un livre, on récupère les vecteurs de ses mots connus.
3. On calcule la moyenne de ces vecteurs (*mean pooling*).
4. On applique une normalisation L2 au vecteur du livre.
5. Le même modèle Word2Vec transforme les livres du test ; il n'est pas réentraîné sur le test.

Chaque livre est ainsi représenté par un vecteur de 100 nombres.

**Gestion des mots OOV (Out Of Vocabulary)**

`min_count=1` conserve les mots rares du train. Cependant, un mot qui n'apparaît jamais dans le vocabulaire appris sur le train reste inconnu dans le test.

Word2Vec classique ignore ces mots lors du calcul du vecteur moyen et mesure leur taux OOV.

Les fichiers générés dans chaque dossier sont :

```text
X_train.npy
X_test.npy
word2vec.model
documents.json
config_and_oov.json
```

### Étape 4 — Entraîner et évaluer les classifieurs

```bash
python -m src.evaluation.evaluate_word2vec
```

Ce script constitue le pipeline principal d'évaluation. Il utilise les mêmes fonctions d'évaluation pour les deux architectures Word2Vec.

L'architecture peut être sélectionnée à l'aide de l'argument `--arch` :

Les deux architectures :

```bash
python -m src.evaluation.evaluate_word2vec
```

Skip-gram uniquement :

```bash
python -m src.evaluation.evaluate_word2vec --arch skipgram
```

CBOW uniquement :

```bash
python -m src.evaluation.evaluate_word2vec --arch cbow
```

Les cinq classifieurs évalués sont :

| Classifieur | Description |
|---|---|
| SVM | Support Vector Machine |
| Decision Tree | Arbre de décision |
| Random Forest | Ensemble d'arbres de décision |
| KNN | K-Nearest Neighbors |
| Logistic Regression | Régression logistique |

**Protocole d'évaluation**

Le script effectue deux évaluations pour chaque architecture.

**A. Évaluation train/test**

- Entraînement sur les 34 livres du train.
- Évaluation sur les 16 livres du test.
- Calcul des métriques : Accuracy, Precision, Recall et F1.
- Génération des matrices de confusion et des prédictions.
- Mesure des temps d'entraînement et de prédiction.

**B. Validation croisée (5-Fold Cross-Validation)**

Une validation croisée stratifiée à cinq plis est effectuée uniquement sur les données du train.

À chaque pli :

- Les livres du train sont séparés en un sous-ensemble d'apprentissage et un sous-ensemble de validation.
- Word2Vec est réentraîné uniquement sur les livres d'apprentissage du pli.
- Les cinq classifieurs sont entraînés sur les vecteurs obtenus.
- Les performances sont mesurées sur les livres de validation.

Word2Vec est donc réentraîné dans chaque pli, ce qui évite d'utiliser les livres de validation pendant l'apprentissage des embeddings.

Les résultats de validation croisée sont présentés sous la forme :

**Moyenne ± écart-type (Mean ± Standard Deviation)**.

Cette présentation permet d'observer à la fois le niveau moyen de performance et sa variabilité entre les cinq plis.

Precision, Recall et F1 sont calculées pour la classe positive, définie comme le deuxième thème dans l'ordre alphabétique des étiquettes. Le nom de cette classe est enregistré dans les fichiers de résultats.

**Paramètres des classifieurs**

| Classifieur | Paramètres principaux |
|---|---|
| SVM | `C=1.0`, `max_iter=10000`, `random_state=42` |
| Decision Tree | `random_state=42` |
| Random Forest | `n_estimators=200`, `random_state=42` |
| KNN | `n_neighbors=5`, `metric=cosine`, `algorithm=brute` |
| Logistic Regression | `C=10.0`, `max_iter=1000`, `random_state=42` |

**Organisation des résultats**

Les résultats de Skip-gram conservent les noms de fichiers historiques :

```text
results/tables/
├── student_3_word2vec_test_results.csv
├── student_3_word2vec_test_predictions.csv
├── student_3_word2vec_cv_folds.csv
├── student_3_word2vec_cv_summary.csv
└── student_3_word2vec_cv_predictions.csv
```

Les résultats de CBOW sont enregistrés séparément avec le préfixe `student_3_word2vec_cbow` :

```text
results/tables/
├── student_3_word2vec_cbow_test_results.csv
├── student_3_word2vec_cbow_test_predictions.csv
├── student_3_word2vec_cbow_cv_folds.csv
├── student_3_word2vec_cbow_cv_summary.csv
└── student_3_word2vec_cbow_cv_predictions.csv
```

Les figures correspondantes sont enregistrées dans :

```text
results/figures/
```

Aucun résultat CBOW ne remplace les fichiers de résultats Skip-gram.

### Étape 5 — Comparer Skip-gram et CBOW

Une fois les deux évaluations terminées, lancer :

```bash
python -m src.evaluation.compare_arch_results
```

Ce script ne réentraîne ni Word2Vec ni les classifieurs. Il lit uniquement les fichiers CSV produits par `evaluate_word2vec.py`.

Il permet de comparer les deux architectures à travers :

- Accuracy sur le test.
- F1-Score sur le test.
- Accuracy moyenne en validation croisée.
- Écart-type de l'Accuracy en validation croisée.
- F1-Score moyen en validation croisée.
- Différences entre CBOW et Skip-gram.

Les différences sont calculées comme suit :

```text
Différence = Score(CBOW) - Score(Skip-gram)
```

Une différence positive indique un meilleur score pour CBOW, tandis qu'une différence négative indique un meilleur score pour Skip-gram.

Le script génère :

**Tableau de comparaison :**

```text
results/tables/student_3_word2vec_skipgram_vs_cbow.csv
```

**Figure de comparaison :**

```text
results/figures/student_3_word2vec_skipgram_vs_cbow.png
```

Le tableau contient également une ligne de moyenne descriptive des cinq classifieurs pour faciliter la lecture des résultats globaux.

Cette moyenne est un résumé descriptif et ne représente pas un sixième classifieur.

**Important :** si les fichiers CSV des deux architectures existent déjà et qu'aucun nouveau calcul n'est nécessaire, il suffit de lancer `compare_arch_results.py`. Il ne lance aucun entraînement.

## 4. Structure du projet

```text
Student3-Word2Vec-Politics-LiteraryCriticism/
│
├── data/
│   ├── metadata/
│   │   └── student_3_books.csv
│   │
│   ├── raw/
│   │   └── student_3_books.jsonl
│   │
│   └── processed/
│       ├── student_3_preprocessed.jsonl
│       │
│       ├── word2vec/
│       │   ├── X_train.npy
│       │   ├── X_test.npy
│       │   ├── word2vec.model
│       │   ├── documents.json
│       │   └── config_and_oov.json
│       │
│       └── word2vec_cbow/
│           ├── X_train.npy
│           ├── X_test.npy
│           ├── word2vec.model
│           ├── documents.json
│           └── config_and_oov.json
│
├── results/
│   ├── figures/
│   │   ├── student_3_word2vec_*.png
│   │   ├── student_3_word2vec_cbow_*.png
│   │   └── student_3_word2vec_skipgram_vs_cbow.png
│   │
│   └── tables/
│       ├── student_3_word2vec_*.csv
│       ├── student_3_word2vec_cbow_*.csv
│       └── student_3_word2vec_skipgram_vs_cbow.csv
│
├── src/
│   ├── scraping/
│   │   └── scraper_safahat.py
│   │
│   ├── preprocessing/
│   │   ├── preprocess_arabic.py
│   │   └── stopwords_ar.txt
│   │
│   ├── vectorization/
│   │   └── vectorize_word2vec.py
│   │
│   └── evaluation/
│       ├── evaluate_word2vec.py
│       └── compare_arch_results.py
│
├── requirements.txt
└── README.md
```

## 5. Points méthodologiques à mentionner dans le rapport

- Word2Vec apprend des relations entre les mots à partir de leurs contextes locaux. Les vecteurs obtenus sont statiques.
- Skip-gram prédit les mots du contexte à partir du mot central, tandis que CBOW prédit le mot central à partir des mots du contexte.
- Les deux architectures utilisent les mêmes paramètres de vectorisation afin de rendre leur comparaison aussi contrôlée que possible.
- La moyenne des embeddings (*mean pooling*) produit un vecteur fixe par document. Cette méthode est simple, mais elle perd l'ordre des mots et une partie de l'information liée à la structure du texte.
- L'entraînement de Word2Vec sur un corpus de quelques dizaines de livres peut produire des embeddings instables. Il faut rapporter le nombre de livres réellement utilisés, la taille du vocabulaire et le taux OOV.
- Une Accuracy élevée sur un petit jeu de test ne prouve pas une généralisation parfaite.
- Le test contient seulement 16 livres : une seule erreur modifie l'Accuracy de 6,25 points de pourcentage. Les différences entre les architectures doivent donc être interprétées avec prudence.
- La validation croisée fournit une estimation complémentaire de la performance et de sa variabilité, mais cinq plis de petite taille restent sensibles à la composition des sous-ensembles.
- Le résultat de la comparaison dépend également du classifieur utilisé. Une architecture peut obtenir de meilleurs scores avec certains classifieurs et de moins bons scores avec d'autres.
- Pour comparer équitablement les quatre représentations du groupe, tous les membres doivent finalement évaluer leurs méthodes sur le même corpus final, avec les mêmes étiquettes et le même découpage train/test. Comparer TF-IDF sur Histoire/Philosophie à Word2Vec sur Politique/Critique littéraire ne permet pas d'isoler l'effet de la représentation.

## 6. Référence bibliographique

T. Sabri, O. El Beggar, M. Kissi, "Comparative study of Arabic text classification using feature vectorization methods", *Procedia Computer Science*, vol. 198, 2022, pp. 269–275.

DOI : https://doi.org/10.1016/j.procs.2021.12.239
