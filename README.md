# 🎤 TED Talks Recommender

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit--learn-Recommender-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
</p>

A complete data science project that explores TED Talks and recommends relevant videos using **TF-IDF content similarity**, **collaborative filtering**, and a **hybrid recommendation strategy**. It includes a ten-stage Jupyter notebook workflow and an interactive Streamlit application.

---

## ✨ Features

- **Explore TED Talks** — search by title, speaker, or description
- **Content-based recommendations** — discover talks with text and topic similarity
- **Personalized recommendations** — filter talks by selected interests
- **Popularity-aware fallback** — rank popular talks in a preference-based view
- **Interactive experience** — browse talk metadata in a Streamlit interface
- **End-to-end workflow** — from raw data and cleaning to model evaluation

## 🖥️ Application Preview

The app provides three views:

| View | Purpose |
|---|---|
| **Home** | Browse and search the available TED Talks |
| **Content-Based Recommendation** | Select a talk and receive its most similar recommendations |
| **User Preference & Hybrid** | Choose interests and receive a personalized shortlist |

---

## 🧠 Recommendation Approaches

### 1. Content-Based Filtering

Talk descriptions and other cleaned text features are transformed with TF-IDF. Cosine similarity identifies talks that share comparable language, themes, and topics.

```text
TED talk text → TF-IDF vectors → cosine similarity → ranked recommendations
```

**Best for:** finding talks related to a particular title, even when user interaction history is limited.

### 2. Collaborative Filtering

A user–talk interaction matrix is used to learn patterns between users and talks. The project explores user similarity and matrix-factorization concepts, including SVD, to recommend content favored by similar users.

**Best for:** surfacing discoveries based on patterns in user behavior.

### 3. Hybrid Filtering

The hybrid notebook combines content similarity and collaborative scores with adjustable weights:

```text
hybrid_score = (content_score × content_weight) + (collaborative_score × cf_weight)
```

A balanced 50/50 configuration is tested as the recommended hybrid setup in the model-evaluation notebook.

---

## 📊 Evaluation

The evaluation notebook compares pure TF-IDF content filtering, SVD collaborative filtering, and hybrid configurations using:

- **Precision@K** — proportion of the top-K recommendations that are relevant
- **Recall@K** — proportion of relevant items successfully returned in the top K

The notebook's final comparison identifies the **0.5 content / 0.5 collaborative** hybrid as the selected configuration, with:

| Metric | Score |
|---|---:|
| Precision@5 | 0.28 |
| Recall@10 | 0.36 |

> These values are part of the project experimentation workflow. They should be revalidated on a larger or production-style interaction dataset before being treated as final production benchmarks.

---

## 📁 Repository Structure

```text
.
├── data/
│   ├── raw/
│   │   ├── ted_main.csv
│   │   ├── ted_talks.csv
│   │   └── ted_transcripts.csv
│   ├── processed/
│   │   └── ted_talks_cleaned.csv
│   └── interaction/
│       └── user_interactions.csv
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
│   ├── 10_model_evaluation.ipynb
│   └── app.py
├── reports/
├── requirements.txt
└── README.md
```

## 🗂️ Data

The cleaned TED dataset contains **2,550 talks** and 23 feature columns. It includes titles, speakers, descriptions, tags, transcripts, categories, views, ratings, events, and other metadata.

The interaction example contains **70 user–talk ratings** across three columns:

- `user_id`
- `talk_id`
- `rating`

The app automatically looks for `data/processed/ted_talks_cleaned.csv` and falls back to the raw TED metadata when the cleaned file is unavailable.

## 🔧 Tech Stack

- **Python** — core programming language
- **Pandas & NumPy** — data loading, cleaning, and transformation
- **Scikit-learn** — TF-IDF, cosine similarity, and collaborative methods
- **Matplotlib & Seaborn** — exploratory and evaluation visualizations
- **Jupyter Notebook** — reproducible analysis and experimentation
- **Streamlit** — interactive web application

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer
- `pip` and `venv`
- A modern browser

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd ted-talks-recommender
```

### 2. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit App

Run the app from the `notebooks` directory so its relative dataset paths resolve correctly:

```bash
cd notebooks
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### 5. Explore the Notebooks

From the project root:

```bash
jupyter notebook
```

Then run the notebooks in numerical order, beginning with `01_data_exploration.ipynb`.

---

## 🧪 Notebook Journey

| Notebook | Main Outcome |
|---|---|
| 01 | Data exploration and suitability analysis |
| 02 | EDA and data-quality assessment |
| 03 | Cleaning, normalization, and text preprocessing |
| 04 | TF-IDF vectorization and similarity analysis |
| 05 | Content-based recommendation engine |
| 06 | Feature selection and quality evaluation |
| 07 | User preference and interaction-data preparation |
| 08 | Collaborative filtering implementation |
| 09 | Content + collaborative hybrid recommendations |
| 10 | Precision/Recall evaluation and alpha-weight tuning |

---

## ⚠️ Limitations

- A sparse or small interaction dataset reduces collaborative-model reliability.
- **Cold-start users** have no meaningful preference history, so the system relies on interests or popular content.
- **Cold-start talks** have limited interaction signals but can still receive content-based exposure.
- TF-IDF captures lexical overlap but can miss deeper semantic relationships.
- Current app-level ratings and hybrid integration are demonstration-oriented and may require production-grade data pipelines before deployment.

## 🔮 Future Improvements

- Add dense embeddings for semantic search
- Use matrix factorization or neural collaborative filtering
- Introduce feedback logging and online personalization
- Implement explicit train/validation/test splitting
- Add precision, recall, coverage, diversity, and novelty metrics
- Persist and version trained similarity matrices
- Add talk thumbnails and external TED links
- Deploy the Streamlit app and provide a Docker setup

## 🤝 Contributing

Contributions are welcome. To contribute:

1. Fork the repository
2. Create a feature branch
3. Make and document your changes
4. Run the app or relevant notebooks
5. Submit a pull request

## 📄 License

No license has been specified for this repository yet. Until a license is added, the project may not be redistributed or reused without permission from the authors.

## 👤 Author

Created as part of a Springboard internship project.
