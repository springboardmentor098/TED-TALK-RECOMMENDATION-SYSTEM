<div align="center">

# 🎙️ TED Talks Hybrid Recommendation System

**Find your next big idea.** A hybrid recommender that blends what a talk is about with what similar listeners enjoy, wrapped in a dark, futuristic Streamlit app.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive_charts-3F4F75?logo=plotly&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Talks](https://img.shields.io/badge/TED_talks-2%2C550-E62B1E)

[Features](#-features) · [The App](#-the-app) · [How It Works](#-how-it-works) · [Quick Start](#-quick-start) · [Structure](#-project-structure) · [Deploy](#-deployment) · [Limitations](#-data-notes-and-limitations)

</div>

---

## ✨ Features

| | Feature | What it does |
|---|---|---|
| 📖 | **Content-based filtering** | TF-IDF (20,000 unigram/bigram features) and cosine similarity over titles, descriptions, tags and transcripts for 2,550 talks. Titles, descriptions and tags are weighted more heavily for sharper topical matches, with transcript context kept. |
| 👥 | **Collaborative filtering** | User-based cosine similarity over simulated ratings (18 users x 100 talks). |
| ✨ | **Tuned hybrid model** | 80% content + 20% collaborative, 5 neighbours, min-max normalisation, de-duplication, and cold-start fallbacks to content similarity and popularity. |
| 🖥️ | **Interactive web app** | Three views, ranked search, topic filters, one-click "Explore similar" and hover-driven talk cards. |
| 📊 | **Visual analytics** | Plotly charts with hover tooltips: similarity orbit, topic universe, similarity scores, score contributions and model comparison. |
| 🧪 | **Automated tests** | Unit tests and Streamlit `AppTest` integration tests in `tests/`. |

---

## 🚀 The App

| View | What you can do |
|---|---|
| 🔍 **Discover** | Search by title, speaker or keyword, or pick a topic. Choose a talk to get similar talks as hover cards, a **similarity orbit** (closer bubble = more similar, bigger bubble = more views), a similarity chart, the **topic universe** treemap, and shelves like *Most watched*. |
| 🎯 **For you** | Pick an example listener, or build your own profile from topics and a few ratings (session only). Switch between *Hybrid Blend*, *Similar Content* and *Community Taste*, and see why each talk ranked where it did. |
| 🔬 **Model lab** | Compare the three recommendation styles side by side, tune the content/collaborative blend, and explore the evaluation results. |

**Interface highlights**

- 🌌 Dark glass theme with an animated background and a cursor-following glow
- 🖱️ Hover a card to reveal its description and tags; every card has a score meter
- 📈 Every chart shows exact values on hover
- ♿ Respects reduced-motion settings, and hover reveals stay visible on touch screens

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[TED talks<br/>2,550] --> B[TF-IDF vectors]
    B --> C[Content model<br/>cosine similarity]
    D[Simulated ratings<br/>18 users x 100 talks] --> E[Collaborative model<br/>similar listeners]
    C --> F{Hybrid blend<br/>80% content / 20% CF}
    E --> F
    F --> G[Ranked recommendations]
    G --> H[Streamlit app]
```

1. **Content model:** each talk becomes a TF-IDF vector, and the talks closest in cosine similarity to your selection are recommended.
2. **Collaborative model:** finds listeners with similar rating patterns and predicts ratings for talks they liked.
3. **Hybrid model:** normalises both scores to 0-1, blends them 80/20, removes duplicates, and falls back gracefully when there is no interaction history.

### 📏 Evaluation

Held-out split, simulated ratings, 18 example profiles.

| Model | Precision@5 | Recall@5 | F1@5 | F1@5 at a glance |
|---|---|---|---|---|
| Collaborative filtering (0.0 CB / 1.0 CF) | 0.322 | 0.391 | 0.352 | `█████████░░░░░░░░░░░░░░░░` |
| Hybrid balanced (0.5 CB / 0.5 CF) | 0.389 | 0.478 | 0.427 | `███████████░░░░░░░░░░░░░░` |
| **Hybrid tuned (0.8 CB / 0.2 CF), selected** | **0.467** | **0.595** | **0.519** | `█████████████░░░░░░░░░░░░` |
| Content-based only (1.0 CB / 0.0 CF) | 0.444 | 0.570 | 0.495 | `████████████░░░░░░░░░░░░░` |

> [!NOTE]
> A separate TED related-talk check gives Precision@5 = 0.458. Scores are ranking signals, not probabilities, and results on simulated data do not guarantee how real viewers will respond.

---

## ⚡ Quick Start

**Requirements:** Python 3.10 or newer is recommended, plus `pip`.

### 1. Install

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><b>macOS / Linux</b></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

</details>

> [!IMPORTANT]
> `requirements.txt` must include `plotly`, which powers the interactive charts. If it is missing, run `pip install plotly` and add it to the file.

### 2. Run the app

```powershell
python -m streamlit run app.py
```

Without activating the environment on Windows: `.\.venv\Scripts\python.exe -m streamlit run app.py`

Then open **http://localhost:8501**.

> [!TIP]
> On first launch, if `models/tfidf_artifacts.joblib` is missing, the engine builds and caches it from `data/processed/ted_talks_cleaned.csv`. Later starts load in about 0.2 seconds. After editing `.streamlit/config.toml` or `ui_theme.py`, restart Streamlit so the theme reloads.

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

## 🗂️ Project Structure

<details>
<summary><b>Click to expand</b></summary>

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

</details>

---

## 🛠️ Troubleshooting

<details>
<summary><b>Common problems and fixes</b></summary>

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: plotly` | `pip install plotly` and add it to `requirements.txt`. |
| `ModuleNotFoundError: src` | Run the command from the project root, next to `app.py`. |
| Theme looks light or unstyled | Check that `.streamlit/config.toml` exists in the project root, then restart Streamlit. |
| Cursor glow or card tilt missing | Hard refresh the page (Ctrl+F5). The glass look and charts still work without them. |
| Port 8501 already in use | `python -m streamlit run app.py --server.port 8502` |
| First start is slow | The TF-IDF cache is being built once; later starts are fast. |

</details>

---

## ☁️ Deployment

Deploy for free on **Streamlit Community Cloud**:

1. Push your final branch (`ajay/final`) to GitHub (`springboardmentor098/TED-TALK-RECOMMENDATION-SYSTEM`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app**, then choose the repository, the branch `ajay/final` and the main file `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` and starts the app.

---

## ⚠️ Data Notes and Limitations

- `data/raw/ted_talks_merged.csv` is never modified.
- User interactions are **simulated** (18 users, 100 talks, 810 rows) because the source data has aggregate reaction counts, not individual user logs.
- 2,450 of 2,550 talks have no interaction history. The hybrid model handles them with content similarity and popularity fallbacks.
- Custom ratings in the app live only in your browser session and are never written to the project data.
- Do not commit `.venv/` to Git.

---

<div align="center">

**Built by Ajay** 

*Ideas worth exploring.* 🎙️

</div>
