# Classification de livres arabes — Étudiant 3 (Word2Vec)

**Mini-projet NLP — Master 2 HPC, USTHB 2026/2027**

Cette version reprend l'organisation du dépôt de référence de l'étudiant 2, mais adapte la collecte aux deux thèmes de l'étudiant 3 et remplace TF-IDF par Word2Vec.

## 1. Votre mission

- Collecter au minimum 25 livres du thème **Politique** (`politique`).
- Collecter au minimum 25 livres du thème **Critique littéraire** (`critique_litteraire`).
- Nettoyer les textes arabes.
- Apprendre des embeddings Word2Vec.
- Transformer chaque livre en un vecteur de taille fixe.
- Entraîner et comparer les cinq classifieurs du projet : SVM, Decision Tree, Random Forest, KNN et Logistic Regression.

## 2. Installation

Depuis la racine de ce dossier :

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

Puis :

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Exécution du pipeline

Exécuter les commandes depuis la racine du projet, dans cet ordre.

### Étape 1 — Collecter les livres

```bash
python -m src.scraping.scraper_safahat --limit 25
```

Le script utilise les catégories Safahat suivantes :

- Politique : <https://www.safahat.org/books/categories/politics/>
- Critique littéraire : <https://www.safahat.org/books/categories/literary.criticism/>

Le script collecte les chapitres, attend entre les requêtes, vérifie `robots.txt`, reprend les livres déjà récupérés et évite les URLs dupliquées. Il écrit les textes dans `data/raw/student_3_books.jsonl` et les métadonnées dans `data/metadata/student_3_books.csv`.

Si le site bloque une requête ou si le nombre de livres est inférieur à 25 par thème, relancer la commande après avoir vérifié le message affiché. Le script ne garantit pas qu'un livre sera récupéré si sa page ou ses chapitres ne sont pas accessibles.

### Étape 2 — Prétraiter l'arabe

```bash
python -m src.preprocessing.preprocess_arabic
```

Le prétraitement reprend les opérations du dépôt de référence :

1. Suppression des signes diacritiques et du tatweel.
2. Normalisation de certaines variantes de lettres arabes.
3. Tokenization : garder les séquences de lettres arabes.
4. Suppression des stopwords.
5. Suppression des tokens d'une seule lettre.
6. Étiquetage des documents trop courts (`too_short`).
7. Découpage stratifié par thème : environ 2/3 train et 1/3 test, avec `SEED=42`.

Le fichier généré est `data/processed/student_3_preprocessed.jsonl`.

### Étape 3 — Vectoriser avec Word2Vec

```bash
python -m src.vectorization.vectorize_word2vec
```

Paramètres utilisés :

| Paramètre | Valeur |
|---|---:|
| Architecture | Skip-gram (`sg=1`) |
| Dimension des embeddings | 100 |
| Fenêtre de contexte | 5 |
| `min_count` | 1 |
| Époques | 30 |
| Seed | 42 |

**Comment un livre devient-il un vecteur ?**

1. Word2Vec apprend un vecteur de 100 dimensions pour chaque mot observé dans les livres du train.
2. Pour représenter un livre, on récupère les vecteurs de ses mots connus.
3. On calcule la moyenne de ces vecteurs (*mean pooling*).
4. On applique une normalisation L2 au vecteur du livre.
5. Le même modèle Word2Vec transforme les livres du test ; il n'est jamais réentraîné sur le test.

Ainsi, chaque livre est représenté par un vecteur de 100 nombres, au lieu d'un vecteur contenant une dimension par mot comme dans TF-IDF.

**Attention à OOV :** `min_count=1` conserve les mots rares du train, mais un mot qui n'apparaît jamais dans le train reste inconnu dans le test. Le code l'ignore lors de la moyenne et mesure le taux OOV. Word2Vec classique n'est pas un modèle subword et ne supprime donc pas entièrement ce problème.

Les fichiers sont créés dans `data/processed/word2vec/` : `X_train.npy`, `X_test.npy`, `word2vec.model`, `documents.json` et `config_and_oov.json`.

### Étape 4 — Entraîner et évaluer les classifieurs

```bash
python -m src.evaluation.evaluate_word2vec
```

Les cinq modèles utilisent les mêmes vecteurs Word2Vec. Le script effectue :

- une évaluation train/test selon le découpage défini au prétraitement ;
- une validation croisée stratifiée (5 folds) sur le train ; Word2Vec est réentraîné à chaque fold uniquement sur les livres d'apprentissage du fold, sans utiliser ceux de validation. Résultats en moyenne ± écart-type.

Métriques : Accuracy, Precision, Recall et F1. Precision, Recall et F1 sont calculées pour le deuxième thème dans l'ordre alphabétique des étiquettes. Le nom de cette classe positive apparaît dans les CSV.

Les résultats et les figures sont écrits dans `results/tables/` et `results/figures/`.

## 4. Structure du projet

```text
Student3-Word2Vec-Politics-LiteraryCriticism/
├── data/
│   ├── metadata/
│   ├── raw/
│   └── processed/
├── results/
│   ├── figures/
│   └── tables/
├── src/
│   ├── scraping/scraper_safahat.py
│   ├── preprocessing/preprocess_arabic.py
│   ├── preprocessing/stopwords_ar.txt
│   ├── vectorization/vectorize_word2vec.py
│   └── evaluation/evaluate_word2vec.py
├── requirements.txt
└── README.md
```

## 5. Points méthodologiques à mentionner dans le rapport

- Word2Vec apprend les relations entre mots à partir de leurs contextes locaux ; les vecteurs obtenus sont statiques.
- La moyenne des embeddings produit un vecteur fixe par document. Elle est simple, mais elle perd l'ordre des mots et une partie de l'information sur la structure du texte.
- L'entraînement de Word2Vec sur seulement quelques dizaines de livres peut produire des embeddings instables. Il faut rapporter le nombre de livres réellement utilisés, la taille du vocabulaire et le taux OOV, et interpréter les scores avec prudence.
- Une Accuracy élevée sur un petit jeu de test ne prouve pas une généralisation parfaite.
- Pour comparer équitablement les quatre représentations du groupe, tous les membres doivent finalement évaluer leurs méthodes sur le **même corpus final**, avec les mêmes étiquettes et le même découpage train/test. Comparer TF-IDF sur Histoire/Philosophie à Word2Vec sur Politique/Critique littéraire ne permet pas d'isoler l'effet de la représentation.

## 6. Référence

T. Sabri, O. El Beggar, M. Kissi, “Comparative study of Arabic text classification using feature vectorization methods”, *Procedia Computer Science*, vol. 198, 2022, pp. 269–275. DOI: <https://doi.org/10.1016/j.procs.2021.12.239>.
