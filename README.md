# TED Talks Hybrid Recommendation System

A recommendation engine and interactive web app that helps you find your next TED Talk. It combines **content-based filtering**, **collaborative filtering** and a **tuned hybrid model**, served through a dark, futuristic **Streamlit** interface with hover effects and interactive charts.

Built as an end-to-end internship project covering **Tasks 1-12**: data exploration, cleaning, TF-IDF, three recommenders, evaluation, the web app and automated tests.

---

## Features

| Area | What it does |
|---|---|
| Content-based filtering | TF-IDF (20,000 unigram/bigram features) with cosine similarity over titles, descriptions, tags and transcripts for 2,550 talks. Titles, descriptions and tags are weighted more heavily so topical matches rank higher, while transcript context is kept. |
| Collaborative filtering | User-based cosine similarity over simulated ratings (18 users x 100 talks). |
| Tuned hybrid model | 80% content + 20% collaborative, 5 neighbours, min-max score normalisation, de-duplication, and cold-start fallbacks to content similarity and popularity. |
| Web app | Three views (Discover, For you, Model lab) with ranked search, topic filters, one-click "Explore similar", and hover-driven talk cards. |
| Visual analytics | Interactive Plotly charts: similarity orbit, topic universe, similarity scores, score contributions and model comparison. |
| Tests | Unit tests and Streamlit `AppTest` integration tests in `tests/`. |

---

## The App

| View | What you can do |
|---|---|
| **Discover** | Search by title, speaker or keyword, or pick a topic (Technology, Creativity, Psychology, Science). Choose a talk to see similar talks as hover cards, a **similarity orbit** (closer bubble = more similar, bigger bubble = more views), a similarity-score chart, the **topic universe** treemap, and shelves such as Most watched. |
| **For you** | Pick an example listener or build your own profile from topics and a few ratings (session only). Switch between Hybrid Blend, Similar Content and Community Taste, then see a score-contribution chart showing why each talk ranked where it did. |
| **Model lab** | Compare the three recommendation styles side by side for any example listener, adjust the content/collaborative blend, and see the evaluation results. |

**Interface highlights**

- Dark glass theme with an animated background and a cursor-following glow.
- Hover a talk card to read its description and tags; each card has a score meter.
- Every chart shows exact values on hover.
- Respects reduced-motion settings; hover reveals stay visible on touch screens.

---

## How the Recommendations Work

1. **Content model:** each talk becomes a TF-IDF vector; talks closest in cosine similarity to the selected talk are recommended.
2. **Collaborative model:** finds listeners with similar rating patterns and predicts ratings for talks they liked.
3. **Hybrid model:** normalises both scores to 0-1, blends them 80/20, removes duplicates and falls back gracefully when a talk or profile has no interaction history.

### Evaluation (held-out, simulated ratings, 18 example profiles)

| Model | Precision@5 | Recall@5 | F1@5 |
|---|---|---|---|
| Collaborative filtering (0.0 CB / 1.0 CF) | 0.322 | 0.391 | 0.352 |
| Hybrid balanced (0.5 CB / 0.5 CF) | 0.389 | 0.478 | 0.427 |
| **Hybrid tuned (0.8 CB / 0.2 CF), selected** | **0.467** | **0.595** | **0.519** |
| Content-based only (1.0 CB / 0.0 CF) | 0.444 | 0.570 | 0.495 |

A separate TED related-talk check gives Precision@5 = 0.458. Scores are ranking signals, not probabilities, and results on simulated data do not guarantee how real viewers would respond.

---

## Project Structure

```text
TED_Talks_Recommendation_Ajay/
├── app.py                               # Streamlit web application
├── ui_theme.py                          # Theme, CSS effects, hover cards and Plotly charts
├── src/
│   ├── __init__.py
│   └── recommender.py                   # Content-based, collaborative and hybrid engine
├── tests/
│   ├── test_recommender.py              # Unit and edge-case tests
│   └── test_app.py                      # Streamlit AppTest integration tests
├── notebooks/                           # 01-10: exploration to model evaluation
├── data/
│   ├── raw/ted_talks_merged.csv         # Original dataset (2,550 rows x 18 cols), never modified
│   ├── processed/ted_talks_cleaned.csv  # Cleaned dataset (2,550 rows x 26 cols)
│   └── interaction/user_interactions.csv  # Simulated ratings (810 rows)
├── models/
│   └── tfidf_artifacts.joblib           # Cached TF-IDF vectorizer and matrix (~10.7 MB)
├── docs/
│   ├── TECHNICAL_DOCUMENTATION.md       # Architecture, maths, evaluation, deployment
│   └── PROJECT_PRESENTATION.md          # Presentation and live demo script
├── reports/                             # Observation reports and validation notes
├── .streamlit/config.toml               # Dark theme settings for Streamlit
└── requirements.txt
```

---

## Quick Start

**Requirements:** Python 3.10 or newer is recommended, plus `pip`.

### 1. Install

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` must include `plotly`, which powers the interactive charts. If it is missing, run `pip install plotly` and add it to the file.

### 2. Run the app

```powershell
python -m streamlit run app.py
```

Without activating the environment (Windows): `.\.venv\Scripts\python.exe -m streamlit run app.py`

Open `http://localhost:8501`. On first launch, if `models/tfidf_artifacts.joblib` is missing, the engine builds and caches it from `data/processed/ted_talks_cleaned.csv`; later starts load in about 0.2 seconds.

After changing `.streamlit/config.toml` or `ui_theme.py`, stop and restart Streamlit so the theme reloads.

### 3. Run the tests

```powershell
python -m pytest -v
```

### 4. Run the notebooks (Tasks 1-10)

```powershell
python -m jupyter notebook
```

Run `notebooks/01` to `10` in order if you need to recreate the processed data or evaluation plots.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: plotly` | `pip install plotly` and add it to `requirements.txt`. |
| `ModuleNotFoundError: src` | Run the command from the project root, next to `app.py`. |
| Theme looks light or unstyled | Check `.streamlit/config.toml` exists in the project root, then restart Streamlit. |
| Cursor glow or card tilt missing | Hard refresh the page (Ctrl+F5). The glass look and charts still work without them. |
| Port 8501 already in use | `python -m streamlit run app.py --server.port 8502` |
| First start is slow | The TF-IDF cache is being built once; later starts are fast. |

---

## Deployment (Streamlit Community Cloud)

1. Push your final branch (`ajay/final`) to GitHub (`springboardmentor098/TED-TALK-RECOMMENDATION-SYSTEM`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app** and choose the repository, the branch `ajay/final`, and main file `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` and starts the app.

---

## Data Notes and Limitations

- `data/raw/ted_talks_merged.csv` is never modified.
- User interactions are **simulated** (18 users, 100 talks, 810 rows) because the source data has aggregate reaction counts, not individual user logs.
- 2,450 of 2,550 talks have no interaction history. The hybrid model handles them with content similarity and popularity fallbacks.
- Custom ratings in the app live only in your browser session and are never written to the project data.
- Do not commit `.venv/` to Git.

---

## Author

Ajay
