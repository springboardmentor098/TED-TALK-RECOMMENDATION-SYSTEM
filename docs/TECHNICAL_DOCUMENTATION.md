# Technical Documentation — TED Talks Hybrid Recommendation System

## 1. System Architecture

The system follows a clean three-layer architecture separating data preparation, recommendation logic, and the user-facing application:

```text
+-------------------------------------------------------------------+
|                   Presentation Layer (app.py)                     |
|  Home | Talk Explorer | Personalized Hybrid | Interests | Eval    |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|               Model & Engine Layer (src/recommender.py)           |
|  - TedHybridRecommender                                           |
|  - Content-Based (TF-IDF + Cosine Similarity)                     |
|  - User-Based Collaborative Filtering (Cosine User Similarity)    |
|  - Weighted Hybrid Combiner + Deduplicator + Cold-Start Fallbacks |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                      Data & Artifact Layer                        |
|  - data/processed/ted_talks_cleaned.csv (2,550 talks)             |
|  - data/interaction/user_interactions.csv (18 users, 810 rows)    |
|  - models/tfidf_artifacts.joblib (cached vectorizer & matrix)     |
+-------------------------------------------------------------------+
```

---

## 2. Data Pipeline & Feature Engineering

- **Raw dataset:** `data/raw/ted_talks_merged.csv` (2,550 rows × 18 columns).
- **Cleaning (Task 3):** Lowercasing, punctuation cleanup, URL-based deduplication, retaining all 86 talks with missing transcripts (empty string), deriving unique `talk_id` from `name`, and preserving both unweighted `combined_text` and recommendation-specific `recommendation_text`. The latter repeats title, description, and tags before adding the transcript, giving concise topic metadata more influence.
- **Interaction dataset (Task 7):** Reproducible (`seed=42`) simulated interaction matrix across 18 users (`user_01`–`user_18`) and 100 sampled talks (45 ratings per user, 810 total rows, explicit rating `1`–`5`, `liked` flag for `rating >= 4`).

---

## 3. Recommendation Algorithms

### 3.1 Content-Based Filtering
- **Vectorizer:** `TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2), min_df=2)` fitted on `recommendation_text`, producing a `(2550, 20000)` sparse matrix. Repeating metadata terms strengthens topical matching without discarding transcript context.
- **Item-to-Item (`recommend_by_title`):** Computes cosine similarity between the selected talk's TF-IDF vector and all other talks, excluding the seed talk.
- **User-Level Profile (`recommend_content_for_user`):** Builds a rating-weighted profile vector from talks the user rated `>= 4` (weight `max(rating - 2.5, 0.5)`), L2-normalizes it, and scores all unrated candidate talks. Raw cosine similarities are min-max scaled to `[0, 1]`.

### 3.2 User-Based Collaborative Filtering
- Builds an `18 × 100` `user_item_matrix` (zero-filled for unrated talks).
- Computes `18 × 18` user-user cosine similarity.
- For each unrated talk, predicts a rating via similarity-weighted average across the top `n_neighbors` (default `5`) similar users who rated that talk, normalized to `[0, 1]` via `(predicted_rating - 1.0) / 4.0`.

### 3.3 Weighted Hybrid Combination
1. Generate normalized CB scores (`cb_score_norm`) and CF scores (`cf_score_norm`).
2. Outer-merge candidate results on `talk_id` and remove duplicates (`drop_duplicates(subset=["talk_id"])`).
3. Exclude all talks already rated by the user.
4. Compute final score:
   $$\text{hybrid\_score} = w_{\text{cb}} \cdot \text{cb\_score\_norm} + w_{\text{cf}} \cdot \text{cf\_score\_norm}$$
   with default tuned weights **$w_{\text{cb}} = 0.80, w_{\text{cf}} = 0.20$**.
5. Rank descending by `hybrid_score` (tie-breaking on `cb_score_norm`).

### 3.4 Cold-Start & Error Handling
- **Unknown/empty `user_id`:** Uses `Cold-Start Content Fallback` (if a seed talk is supplied) or `Popularity Fallback` (sorted by `views`).
- **Custom new user (`recommend_for_custom_user`):** Encodes user-selected TED topics via `vectorizer.transform` and combines with any live 1–5 star ratings (also computing dynamic CF neighbor similarity if any rated talk overlaps the 100-talk interaction catalog).
- **Invalid inputs:** Raises descriptive `ValueError` (e.g. close-match title suggestions via `difflib`) and surfaces friendly `st.error` / `st.warning` banners in `app.py`.

---

## 4. Evaluation Summary (Task 10)

Evaluated on a stratified 75/25 per-user held-out split (`612` train / `198` test interactions, `71` relevant held-out talks with `rating >= 4`, zero leakage, `n_neighbors=5`):

| Model | Held-Out P@5 | Held-Out R@5 | Held-Out F1@5 | Held-Out P@10 | Held-Out R@10 |
|---|---|---|---|---|---|
| Collaborative Filtering (`0.0 CB / 1.0 CF`) | 0.3222 | 0.3907 | 0.3522 | 0.3667 | 0.9333 |
| Hybrid Balanced (`0.5 CB / 0.5 CF`) | 0.3889 | 0.4778 | 0.4269 | **0.3778** | **0.9583** |
| **Hybrid Tuned (`0.8 CB / 0.2 CF`)** | **0.4667** | **0.5954** | **0.5187** | 0.3500 | 0.8917 |
| Content-Based Only (`1.0 CB / 0.0 CF`) | 0.4444 | 0.5704 | 0.4952 | 0.3500 | 0.8917 |

Additional checks:
- **CF Rating Error:** `RMSE = 1.0998`, `MAE = 0.8391` (`86.4%` held-out coverage).
- **TED `related_talks` Benchmark (200 talks):** Content-Based TF-IDF achieved `Precision@5 = 0.458`, `Recall@5 = 0.3867`, `Precision@10 = 0.3025`, `Recall@10 = 0.5092`.

---

## 5. Testing & Performance

- **Startup optimization:** `models/tfidf_artifacts.joblib` (`10.7 MB`) reduces TF-IDF initialization from `~31s` to `~0.2s` and avoids keeping full transcript strings in memory during serving. The artifact includes a feature-version marker so older unweighted vectors rebuild automatically.
- **Test suite:** `python -m pytest -v` executes 36 tests across `tests/test_recommender.py` (30 unit/edge tests) and `tests/test_app.py` (6 Streamlit `AppTest` UI integration tests).

---

## 6. Known Limitations

1. **Item Cold Start:** 2,450 of 2,550 talks (96.1%) lack interaction history.
2. **Data Sparsity:** 55.0% missing in the 18 × 100 interaction submatrix; 98.2% missing across all 2,550 talks.
3. **Simulated Interactions:** Simulated keyword-biased ratings favor text similarity; real user logs would strengthen CF signals.
4. **Zero-Filling in CF:** Basic user-user cosine CF treats unobserved cells as `0.0` rather than missing values.
