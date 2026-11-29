# TED Talks Hybrid Recommendation System

End-to-end TED Talks recommendation engine and interactive **Streamlit web application** covering **Tasks 1–12** of the internship project.

## Highlights

- **Content-Based Filtering:** TF-IDF (`20,000` unigram/bigram features) + cosine similarity across talk titles, descriptions, tags, and transcripts (`2,550` TED Talks). Title, description, and tags are emphasized to improve topical matches while retaining transcript context.
- **Collaborative Filtering:** User-based cosine similarity over simulated user ratings (`18` users × `100` talks).
- **Tuned Hybrid Model:** Weighted score combination (`80% Content-Based + 20% Collaborative Filtering`, `n_neighbors=5`) with min-max normalization, deduplication, and cold-start fallbacks.
- **Interactive Web App:** Three-view Discover, For You, and Model Lab experience with ranked search, quick topic filters, topic shelves, one-click similar-talk exploration, responsive talk cards, similarity and score-contribution charts, and a grouped model-metric comparison (`app.py`).
- **Automated Tests:** 34 unit and Streamlit `AppTest` integration tests (`tests/`).

---

## Project Structure

```text
TED_Talks_Recommendation_Ajay/
├── app.py                              # Streamlit web application (Task 11)
├── src/
│   ├── __init__.py
│   └── recommender.py                  # Unified CB, CF, and Hybrid engine (Tasks 9-11)
├── tests/
│   ├── test_recommender.py             # Unit & edge-case tests (Task 12)
│   └── test_app.py                     # Streamlit AppTest integration tests (Task 12)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_eda_data_quality.ipynb
│   ├── 03_data_cleaning_preprocessing.ipynb
│   ├── 04_tfidf_vectorization.ipynb
│   ├── 05_content_based_recommendation.ipynb
│   ├── 06_feature_selection_evaluation.ipynb
│   ├── 07_user_interaction_data.ipynb
│   ├── 08_collaborative_filtering.ipynb
│   ├── 09_hybrid_recommendation.ipynb
│   └── 10_model_evaluation.ipynb
├── data/
│   ├── raw/ted_talks_merged.csv        # Original dataset (2,550 rows × 18 cols)
│   ├── processed/ted_talks_cleaned.csv # Cleaned dataset (2,550 rows × 26 cols)
│   └── interaction/user_interactions.csv # Simulated user ratings (810 rows)
├── models/
│   └── tfidf_artifacts.joblib          # Cached TF-IDF vectorizer & matrix (~10.7 MB)
├── docs/
│   ├── TECHNICAL_DOCUMENTATION.md      # Architecture, math, evaluation & deployment
│   └── PROJECT_PRESENTATION.md         # Final presentation & live demo script
├── reports/                            # Observation reports & validation notes
├── .streamlit/config.toml              # Streamlit theme & server config
└── requirements.txt
```

---

## Setup & Installation (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Application, Tests, and Notebooks

### 1. Launch the Streamlit Web App
```powershell
python -m streamlit run app.py
```
or 
.\.venv\Scripts\python.exe -m streamlit run app.py

Then open `http://localhost:8501` in your browser.

> Note: On first launch, if `models/tfidf_artifacts.joblib` is missing, the engine automatically builds and caches it from `data/processed/ted_talks_cleaned.csv`. Subsequent startups load in ~0.2 seconds.

### 2. Run the Automated Test Suite
```powershell
python -m pytest -v
```
Runs 36 tests covering valid/invalid inputs, cold-start fallbacks, score ordering, deduplication, topical match ordering, interactive navigation, and all three app views.

### 3. Run the Jupyter Notebooks (Tasks 1–10)
```powershell
python -m jupyter notebook
```
Run `notebooks/01` through `10` sequentially if recreating processed data or model evaluation plots from scratch.

---

## Deployment (Streamlit Community Cloud)

This repository is ready for one-click deployment on **Streamlit Community Cloud**:

1. Push your final branch (`ajay/final`) to GitHub (`springboardmentor098/TED-TALK-RECOMMENDATION-SYSTEM`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app** and select:
   - **Repository:** `springboardmentor098/TED-TALK-RECOMMENDATION-SYSTEM`
   - **Branch:** `ajay/final`
   - **Main file path:** `app.py`
4. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and start `app.py`.

---

## Important Notes & Limitations

- **Keep raw data unchanged:** `data/raw/ted_talks_merged.csv` is never modified.
- **Simulated user interactions:** `data/interaction/user_interactions.csv` (18 users, 100 talks, 810 rows) is simulated practice data created in Task 7 because the source CSV contains aggregate reaction counts rather than individual user logs.
- **Cold-start & sparsity:** 2,450 of 2,550 talks have no user interaction history; the hybrid model handles these seamlessly using Content-Based similarity and popularity fallbacks.
- **Virtual environment:** Do not commit `.venv/` to Git.
