# Personalized TED Talks Recommendation System Using Machine Learning

## 1. Project Overview

The Personalized TED Talks Recommendation System is a machine learning project that recommends TED Talks based on their content and user preferences.

The system uses Natural Language Processing (NLP), TF-IDF vectorization, cosine similarity, and collaborative filtering to generate personalized recommendations.

It provides three recommendation approaches:

- **Content-Based Recommendation:** Suggests talks similar to a selected TED Talk based on its content.
- **User Preferences Recommendation:** Uses user ratings and similarities between users to recommend talks.
- **Hybrid Recommendation:** Combines content-based and collaborative filtering scores to generate recommendations.

A Streamlit dashboard allows users to explore TED Talks, provide ratings, and receive recommendations.

## 2. Objectives

- Collect and inspect the TED Talks dataset.
- Perform exploratory data analysis and data-quality assessment.
- Preprocess TED Talk text data.
- Extract textual features using TF-IDF.
- Build a content-based recommendation model.
- Implement user-based collaborative filtering.
- Develop a hybrid recommendation approach.
- Generate personalized TED Talk recommendations.
- Build an interactive Streamlit dashboard.
- Test the recommendation system with different users and inputs.

## 3. Dataset

- **Dataset:** TED Ultimate Dataset
- **Source:** Kaggle
- **Dataset URL:** https://www.kaggle.com/datasets/miguelcorraljr/ted-ultimate-dataset
- **Local dataset file:** `data/raw/ted_talks.csv`
- **Records:** 4,005
- **Licence:** CC BY-NC 4.0

The processed dataset is stored at:

`data/processed/ted_talks_cleaned.csv`

Licence details: https://creativecommons.org/licenses/by-nc/4.0/

## 4. Technologies Used

- Python
- Jupyter Notebook
- Visual Studio Code
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Cosine Similarity
- Collaborative Filtering
- Streamlit

## 5. Recommendation Approaches

### Content-Based Recommendation
Uses TF-IDF features and cosine similarity to identify TED Talks with similar textual content.

### User Preferences Recommendation
Uses user ratings and user similarity to predict preferences and recommend talks that a user has not rated.

### Hybrid Recommendation
Combines content-based and collaborative filtering scores to provide recommendations using both talk content and user preferences.

## 6. Project Structure

```text
ted-talks-recommender/
│
├── app.py
├── data/
│   ├── raw/
│   │   └── ted_talks.csv
│   ├── processed/
│   │   └── ted_talks_cleaned.csv
│   └── interaction/
│       └── user_interactions.csv
│
├── notebooks/
├── requirements.txt
├── README.md
└── .venv/
```

## 7. Environment Setup

### Step 1: Create a virtual environment

```powershell
python -m venv .venv
```

### Step 2: Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install required packages

```powershell
python -m pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```powershell
streamlit run app.py
```

Open the local URL displayed in the terminal to access the dashboard.

## 8. Application Features

- Search for TED Talks.
- Explore available TED Talks.
- Select a recommendation approach.
- Create a user profile using a username.
- Rate different TED Talks.
- Save user ratings in the interaction dataset.
- Generate content-based recommendations.
- Generate user preference recommendations.
- Generate hybrid recommendations.

## 9. Testing and Validation

The application was tested for:

- Existing user recognition.
- New user registration.
- User rating functionality.
- Rating persistence.
- Content-based recommendation generation.
- User preference recommendation generation.
- Hybrid recommendation generation.
- Search functionality.
- Invalid and empty username handling.
- Streamlit and recommendation model integration.

## 10. Project Outcome

The project provides an interactive TED Talks recommendation system that generates recommendations using talk content and user preferences.

Users can explore talks, submit ratings, and receive personalized recommendations through a Streamlit dashboard.

## 11. Licence and Attribution

The dataset is identified as being distributed under the Creative Commons Attribution-NonCommercial 4.0 International licence.

Appropriate attribution must be provided, and the dataset must be used according to its licence terms.
## Live Application

Deployed Project Link: https://ted-talk-recommendation-system-jsmnfmjhkiumxikebb4gxq.streamlit.app/
